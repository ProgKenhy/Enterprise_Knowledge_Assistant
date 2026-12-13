import shutil
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from sqlalchemy import NullPool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from testcontainers.postgres import PostgresContainer
from testcontainers.redis import RedisContainer

from eka.config import settings
from eka.db.models import Base, Tenant, User, UserRole
from eka.deps import get_db_session, get_redis_client
from eka.main import app
from eka.services.auth import get_password_hash
from eka.services.token import create_token_pair

# ──────────────────────────────────────────────
# Тестовая БД
# ──────────────────────────────────────────────


@pytest.fixture(scope="session")
def redis_container():
    with RedisContainer("redis:7-alpine") as container:
        yield container


@pytest_asyncio.fixture
async def pending_redis(redis_container):
    async with Redis(
        host=redis_container.get_container_host_ip(),
        port=int(redis_container.get_exposed_port(6379)),
    ) as redis:
        app.dependency_overrides[get_redis_client] = lambda: redis
        yield redis
        app.dependency_overrides.pop(get_redis_client, None)


@pytest.fixture(scope="session")
def postgres_container():
    with PostgresContainer("postgres:18") as postgres:
        yield postgres


@pytest_asyncio.fixture(scope="session")
async def test_engine(postgres_container):
    url = postgres_container.get_connection_url()

    if "://" in url:
        _, address = url.split("://", 1)
        async_url = f"postgresql+asyncpg://{address}"
    else:
        async_url = url.replace("postgresql://", "postgresql+asyncpg://")

    engine = create_async_engine(async_url, echo=False, poolclass=NullPool)
    yield engine

    await engine.dispose()


@pytest.fixture(scope="session")
def db_session_maker(test_engine):
    return async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )


@pytest_asyncio.fixture(scope="session", autouse=True)
async def create_tables(test_engine):
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@pytest_asyncio.fixture(scope="function")
async def db(test_engine):
    """
    Изоляция тестов через транзакцию.
    """
    async with test_engine.connect() as connection:
        transaction = await connection.begin()

        session = AsyncSession(
            bind=connection,
            join_transaction_mode="create_savepoint",
            expire_on_commit=False,
        )

        yield session

        await session.close()
        await transaction.rollback()


# ──────────────────────────────────────────────
# Управление файлами
# ──────────────────────────────────────────────


@pytest.fixture(autouse=True)
def setup_upload_dir(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))

    yield

    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)


@pytest.fixture(autouse=True)
def disable_reranker_for_tests(monkeypatch):
    """Keep the general suite deterministic; reranker behaviour has focused tests."""
    monkeypatch.setattr(settings, "RERANKER_ENABLED", False)


# ──────────────────────────────────────────────
# Тестовый клиент (ИСПРАВЛЕНО)
# ──────────────────────────────────────────────


@pytest_asyncio.fixture(scope="function")
async def client(db: AsyncSession):
    """
    Тестовый клиент, который заставляет FastAPI использовать
    нашу тестовую сессию с настроенным откатом (rollback).
    """

    async def override_get_db():
        yield db

    app.dependency_overrides[get_db_session] = override_get_db

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


# ──────────────────────────────────────────────
# Фабрики тестовых объектов
# ──────────────────────────────────────────────


async def create_tenant(db: AsyncSession, name: str = "Test Corp") -> Tenant:
    from slugify import slugify

    tenant = Tenant(name=name, slug=slugify(name))
    db.add(tenant)
    await db.flush()
    return tenant


async def create_user(
    db: AsyncSession,
    tenant: Tenant,
    email: str = "user@test.com",
    password: str = "password123",
    role: UserRole = UserRole.user,
) -> User:
    user = User(
        email=email,
        hashed_password=get_password_hash(password),
        tenant_id=tenant.id,
        role=role,
    )
    db.add(user)
    await db.flush()
    return user


def auth_headers(user: User) -> dict:
    tokens = create_token_pair(user_id=user.id)
    return {"Authorization": f"Bearer {tokens.access_token}"}


# ──────────────────────────────────────────────
# Готовые фикстуры
# ──────────────────────────────────────────────


@pytest_asyncio.fixture(scope="function")
async def tenant(db):
    return await create_tenant(db)


@pytest_asyncio.fixture
async def regular_user(db, tenant):
    return await create_user(db, tenant, email="user@test.com", role=UserRole.user)


@pytest_asyncio.fixture
async def admin_user(db, tenant):
    return await create_user(db, tenant, email="admin@test.com", role=UserRole.admin)


@pytest.fixture
def user_headers(regular_user):
    return auth_headers(regular_user)


@pytest.fixture
def admin_headers(admin_user):
    return auth_headers(admin_user)


@pytest.fixture(autouse=True)
def mock_celery_tasks():
    """
    Предотвращает реальные вызовы Celery в тестах API.
    Мокает .delay() и .apply_async(), чтобы не было попыток
    подключения к RabbitMQ/Redis, тесты не зависали и работал Ctrl+C.
    """
    with (
        patch("eka.tasks.indexing.index_document.delay") as mock_delay,
        patch("eka.tasks.indexing.index_document.apply_async") as mock_apply,
    ):
        mock_result = MagicMock()
        mock_result.id = "mocked-task-id-12345"

        mock_delay.return_value = mock_result
        mock_apply.return_value = mock_result

        yield mock_delay
