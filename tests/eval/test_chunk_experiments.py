import pytest

from eval.chunking.experiments import parse_child_sizes, validate_test_configuration


def test_parse_child_sizes_accepts_distinct_positive_values():
    assert parse_child_sizes("400,200,600") == [400, 200, 600]


@pytest.mark.parametrize("value", ["", "400,400", "0,200", "abc,200"])
def test_parse_child_sizes_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        parse_child_sizes(value)


@pytest.mark.parametrize(
    ("sizes", "parent_context"),
    [([400, 200], "both"), ([200], "off"), ([200], "on")],
)
def test_validate_test_configuration_accepts_full_run_or_selected_continuation(
    sizes, parent_context
):
    validate_test_configuration("test", sizes, parent_context)


@pytest.mark.parametrize(
    ("sizes", "parent_context"),
    [([400], "off"), ([200], "both"), ([400, 200, 600], "off")],
)
def test_validate_test_configuration_rejects_incomplete_or_ambiguous_test_run(
    sizes, parent_context
):
    with pytest.raises(ValueError):
        validate_test_configuration("test", sizes, parent_context)


def test_validate_test_configuration_does_not_constrain_dev_runs():
    validate_test_configuration("dev", [200], "both")
