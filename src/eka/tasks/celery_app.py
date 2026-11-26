import logging

from celery import Celery
from celery.signals import worker_init
from fastembed import SparseTextEmbedding

from eka.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

celery_app = Celery(
    "eka",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["eka.tasks.indexing"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    broker_connection_retry_on_startup=True,
    task_soft_time_limit=1800,  # 30 минут — предупреждение
    task_time_limit=2400,  # 40 минут — жёсткий лимит
    task_default_queue="indexing",
    task_routes={
        "eka.tasks.indexing.*": {"queue": "indexing"},
    },
)


@worker_init.connect(weak=False)
def preload_models(**kwargs):
    """Однократно прогревает общий cache до запуска дочерних процессов."""
    from fastembed import TextEmbedding

    logger.info("Preloading dense embedding model: %s", settings.EMBEDDING_DENSE_MODEL)
    dense_model = TextEmbedding(model_name=settings.EMBEDDING_DENSE_MODEL)
    logger.info("Dense embedding model cache is ready")
    logger.info("Preloading sparse embedding model: %s", settings.EMBEDDING_SPARSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=settings.EMBEDDING_SPARSE_MODEL)
    logger.info("Sparse embedding model cache is ready")
    del dense_model, sparse_model
