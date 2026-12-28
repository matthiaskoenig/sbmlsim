"""Testing DataSet and Data functionality."""

import logging
import re
from pathlib import Path

import pandas as pd
import pytest

from sbmlsim.data import Data, DataSet, load_pkdb_dataframe, rename_units
from sbmlsim.units import UnitRegistry

data_dir = Path(__file__).parent / "data"


def test_dataset():
    df = pd.DataFrame({"col1": [1, 2, 3], "col2": [2, 3, 4], "col3": [4, 5, 6]})
    dset = DataSet.from_df(
        df, udict={"col1": "mM"}, ureg=UnitRegistry(on_redefinition="ignore")
    )
    assert "col1" in dset.uinfo
    assert dset.uinfo["col1"] == "mM"


def test_Faber1978_Fig1() -> None:
    """Test Faber1978 Fig1."""
    data_path = data_dir / "datasets"
    df = load_pkdb_dataframe(sid="Faber1978_Fig1", data_path=data_path)
    dset = DataSet.from_df(df, udict={}, ureg=UnitRegistry(on_redefinition="ignore"))
    assert "cpep" in dset.uinfo
    assert "time" in dset.uinfo
    assert dset.uinfo["time"] == "min"
    assert dset.uinfo["cpep"] == "pmol/ml"
    assert "time_unit" in dset.columns
    assert dset.time_unit.unique()[0] == "min"
    assert "cpep_unit" in dset.columns
    assert dset.cpep_unit.unique()[0] == "pmol/ml"


def test_Allonen1981_Fig3A() -> None:
    """Test Allonen1981 Fig3A."""
    data_path = data_dir / "datasets"
    df = load_pkdb_dataframe(sid="Allonen1981_Fig3A", data_path=data_path)
    for substance in df.substance.unique():
        dset = DataSet.from_df(
            df[df.substance == substance], ureg=UnitRegistry(on_redefinition="ignore")
        )

        assert "mean" in dset.uinfo
        assert "time" in dset.uinfo
        assert dset.uinfo["time"] == "hr"
        assert dset.uinfo["mean"] == "ng/ml"
        assert "time_unit" in dset.columns
        assert dset.time_unit.unique()[0] == "hr"
        assert "mean_unit" in dset.columns
        assert dset.mean_unit.unique()[0] == "ng/ml"
        assert "unit" not in dset.columns


def test_unit_conversion() -> None:
    """Test unit conversion."""
    data_path = data_dir / "datasets"
    df = load_pkdb_dataframe(sid="Allonen1981_Fig3A", data_path=data_path)

    ureg = UnitRegistry(on_redefinition="ignore")
    Q_ = ureg.Quantity
    Mr = Q_(300, "g/mole")
    for substance in df.substance.unique():
        d = DataSet.from_df(df[df.substance == substance], ureg=ureg)
        d.unit_conversion("mean", factor=1 / Mr)

        assert "mean" in d.uinfo
        assert "time" in d.uinfo
        assert d.uinfo["time"] == "hr"

        # check that units converted correctly
        mean_unit = ureg.Unit(d.uinfo["mean"])
        assert mean_unit.dimensionality == ureg.Unit("mole/meter**3").dimensionality

        # check that factor applied correctly
        assert d["mean"].values[0] < 0.00004
        assert d["mean"].values[0] > 0.00003


def test_dataset_external_units_are_columns() -> None:
    """A unit of the `udict` is a `*_unit` column, like the units of the table."""
    df = pd.DataFrame({"col1": [1, 2, 3], "col2": [2, 3, 4]})
    dset = DataSet.from_df(
        df,
        udict={"col1": "mM", "absent": "mg"},
        ureg=UnitRegistry(on_redefinition="ignore"),
    )
    assert list(dset["col1_unit"].unique()) == ["mM"]
    # a unit of a column which the table does not have adds no column
    assert "absent_unit" not in dset.columns
    assert dset.uinfo["absent"] == "mg"


def test_load_pkdb_dataframe_missing(tmp_path: Path) -> None:
    """A dataset which is in none of the data paths names every path."""
    data_path = [tmp_path, data_dir / "datasets"]
    with pytest.raises(FileNotFoundError, match="Faber1978_Fig9") as err:
        load_pkdb_dataframe(sid="Faber1978_Fig9", data_path=data_path)
    assert all(str(p) in str(err.value) for p in data_path)


@pytest.mark.parametrize(
    ("index", "selection", "sid"),
    [
        ("[X]", "[X]", "task__conc__X"),
        ("X", "X", "task__X"),
        ("time", "time", "task__time"),
    ],
)
def test_the_selection_and_sid_of_data(index: str, selection: str, sid: str) -> None:
    """A Data selects what its index names, its sid marks a concentration."""
    data = Data(index, task="task")
    assert data.selection == selection
    assert data.sid == sid


@pytest.mark.parametrize(
    ("data", "selection", "sid", "name", "index"),
    [
        (Data("[X]", task="task"), "[X]", "task__conc__X", "X", "X"),
        (Data("X[1]", task="task"), "X[1]", "task__X_x5b_1_x5d_", "X[1]", "X[1]"),
        (Data("[X]", dataset="dset"), "[X]", "dset__conc__X", "X", "X"),
        (Data("mean", dataset="dset"), "mean", "dset__mean", "mean", "mean"),
        (Data("[X]", task="task", sid="given"), "[X]", "given", "X", "X"),
        # a function is named by its single variable, else by its own index
        (
            Data("[F]", function="Y/2", variables={"Y": Data("[Y]", task="task")}),
            "[F]",
            "conc__F",
            "Y",
            "F",
        ),
        (
            Data(
                "[F]",
                function="Y/Z",
                variables={"Y": Data("Y", task="task"), "Z": Data("Z", task="task")},
            ),
            "[F]",
            "conc__F",
            "F",
            "F",
        ),
    ],
)
def test_the_identifiers_of_data(
    data: Data, selection: str, sid: str, name: str, index: str
) -> None:
    """The brackets of a concentration are part of the selection, not of the names."""
    assert data.selection == selection
    assert data.sid == sid
    assert data.name == name
    assert data.index == index
    assert data.to_dict()["index"] == index
    assert data.to_dict()["selection"] == selection


@pytest.mark.parametrize(
    ("index", "sid"),
    [
        ("X'", "task__X_x27_"),
        ("eigenReal(X)", "task__eigenReal_x28_X_x29_"),
        ("[X']", "task__conc__X_x27_"),
        ("cc(J, X)", "task__cc_x28_J_x2c__x20_X_x29_"),
        ("pk.cmax", "task__pk__cmax"),
        ("Xμ", "task__X_x3bc_"),
    ],
)
def test_the_sid_of_data_encodes_what_is_no_letter_digit_or_underscore(
    index: str, sid: str
) -> None:
    """A selection of roadrunner gives a valid SId, a dot gives `__` (#269)."""
    data = Data(index, task="task")
    assert data.sid == sid
    assert re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", data.sid)
    assert data.selection == index


def test_from_df_ignores_unit_of_missing_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A row without a value has no unit, which is no second unit of the column (#275)."""
    df = pd.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "time_unit": ["hr", "hr", "hr"],
            "meanperiod": [float("nan"), 2.0, 3.0],
            "meanperiod_unit": [float("nan"), "hr", "hr"],
        }
    )
    with caplog.at_level("DEBUG", logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []
    assert dset.uinfo["meanperiod"] == "hr"


def test_from_df_missing_first_unit_is_not_nan() -> None:
    """The unit of a column is never nan, also when the first row has none (#275)."""
    df = pd.DataFrame(
        {
            "value": [float("nan"), 2.0],
            "value_unit": [float("nan"), "mM"],
        }
    )
    dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert dset.uinfo["value"] == "mM"


def test_slices_own_their_units() -> None:
    """The unit conversion of a slice changes no other slice nor the parent (#267)."""
    ureg = UnitRegistry(on_redefinition="ignore")
    df = pd.DataFrame(
        {
            "group": ["a", "a", "b", "b"],
            "value": [1.0, 2.0, 3.0, 4.0],
            "value_unit": ["mM"] * 4,
        }
    )
    dset = DataSet.from_df(df, ureg=ureg)
    a = dset[dset.group == "a"]
    b = dset[dset.group == "b"]
    a.unit_conversion("value", 1000 * ureg.Quantity(1.0, "dimensionless"))
    assert dset.uinfo["value"] == "mM"
    assert b.uinfo["value"] == "mM"
    assert a.uinfo is not dset.uinfo
    assert a.uinfo.ureg is dset.uinfo.ureg
    assert dset["value"].uinfo is not dset.uinfo
    c = dset.copy()
    assert c.uinfo is not dset.uinfo
    c.unit_conversion("value", 1000 * ureg.Quantity(1.0, "dimensionless"))
    assert dset.uinfo["value"] == "mM"


def test_from_df_converts_rows_to_the_first_unit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rows with other units of the same dimension are converted, with their sd."""
    df = pd.DataFrame(
        {
            "value": [1.0, 2000.0, float("nan"), 3000.0],
            "value_sd": [0.1, 100.0, float("nan"), 500.0],
            "value_unit": ["g", "mg", "mg", "mg"],
        }
    )
    with caplog.at_level("DEBUG", logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []
    assert dset.uinfo["value"] == "g"
    assert dset["value"].dropna().tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert dset["value_sd"].dropna().tolist() == pytest.approx([0.1, 0.1, 0.5])
    assert set(dset["value_unit"]) == {"g"}


def test_from_df_unit_column_converts_rows_to_the_first_unit() -> None:
    """The single unit column is converted the same way."""
    df = pd.DataFrame(
        {
            "mean": [float("nan"), 1000.0, 2.0],
            "sd": [float("nan"), 100.0, 0.5],
            "unit": ["g", "mg", "g"],
        }
    )
    dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert dset.uinfo["mean"] == "mg"
    assert dset["mean"].dropna().tolist() == pytest.approx([1000.0, 2000.0])
    assert dset["mean_sd"].dropna().tolist() == pytest.approx([100.0, 500.0])


@pytest.mark.parametrize(
    "errors",
    [
        {"mean_sd": [0.1, 0.2]},
        {"sd": [0.1, 0.2]},
        {"sd": [0.1, float("nan")], "mean_sd": [0.1, float("nan")]},
    ],
)
def test_from_df_the_sd_of_the_mean_is_read_silently(
    errors: dict[str, list[float]], caplog: pytest.LogCaptureFixture
) -> None:
    """The SD of a mean is `sd` or `mean_sd`, both are read without a warning.

    The dataset names it `mean_sd`, and a table which already does, or has
    both columns with the same values, loses nothing.
    """
    df = pd.DataFrame({"mean": [1.0, 2.0], **errors, "unit": ["mg/l", "mg/l"]})
    with caplog.at_level(logging.WARNING, logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert caplog.records == []
    assert "sd" not in dset.columns
    assert dset["mean_sd"].tolist()[0] == pytest.approx(0.1)


def test_from_df_two_different_sds_of_the_mean_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Of two different SDs of the mean, `sd` is used and the loss is reported."""
    df = pd.DataFrame({"mean": [1.0], "sd": [0.1], "mean_sd": [0.2], "unit": ["mg/l"]})
    with caplog.at_level(logging.WARNING, logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert [r.getMessage() for r in caplog.records] == [
        "The columns 'sd' and 'mean_sd' are both the SD of 'mean' and differ, "
        "'sd' is used."
    ]
    assert dset["mean_sd"].tolist() == pytest.approx([0.1])


def test_from_df_incompatible_units_raise() -> None:
    """Units of other dimensions in one column are an error naming them."""
    df = pd.DataFrame({"value": [1.0, 2.0], "value_unit": ["mM", "mg"]})
    with pytest.raises(ValueError, match=r"value.*mM.*mg"):
        DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))


def test_from_df_column_without_units(caplog: pytest.LogCaptureFixture) -> None:
    """A column with no unit at all is an error and has no unit."""
    df = pd.DataFrame({"value": [1.0, 2.0], "value_unit": [float("nan")] * 2})
    with caplog.at_level("DEBUG", logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert any(
        r.levelname == "ERROR" and "units are missing" in r.getMessage()
        for r in caplog.records
    )
    assert "value" not in dset.uinfo


def test_from_df_statistics_without_units(caplog: pytest.LogCaptureFixture) -> None:
    """Statistics with numbers and an empty `unit` column are an error."""
    nan = float("nan")
    df = pd.DataFrame({"mean": [1.0, 2.0], "sd": [0.1, nan], "unit": [nan, nan]})
    with caplog.at_level("DEBUG", logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert any(
        r.levelname == "ERROR" and "has no unit for 'mean'" in r.getMessage()
        for r in caplog.records
    )
    assert "mean" not in dset.uinfo


def test_from_df_empty_column_without_units_is_no_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A column without any number and without any unit has no unit, silently (#310).

    PK-DB writes the time of a scatter table without a reported time as an
    empty `time` and an empty `time_unit` in every row.
    """
    nan = float("nan")
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "x_unit": ["mg/l", "mg/l"],
            "y": [3.0, 4.0],
            "y_unit": ["s", "s"],
            "time": [nan, nan],
            "time_unit": [nan, nan],
        }
    )
    with caplog.at_level("DEBUG", logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert [r.getMessage() for r in caplog.records if r.levelname != "DEBUG"] == []
    assert dict(dset.uinfo.udict) == {"x": "mg/l", "y": "s"}
    assert dset["time"].isna().all()


def test_from_df_empty_statistics_without_units_are_no_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The `unit` column of statistics without any number is no error either (#310)."""
    nan = float("nan")
    df = pd.DataFrame(
        {"x": [1.0, 2.0], "mean": [nan, nan], "sd": [nan, nan], "unit": [nan, nan]}
    )
    with caplog.at_level("DEBUG", logger="sbmlsim.data"):
        dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert [r.getMessage() for r in caplog.records if r.levelname != "DEBUG"] == []
    assert "mean" not in dset.uinfo


def test_from_df_errors_without_units(caplog: pytest.LogCaptureFixture) -> None:
    """An sd without a unit is an error, also when its column has no value."""
    nan = float("nan")
    df = pd.DataFrame(
        {"value": [nan, nan], "value_sd": [0.1, 0.2], "value_unit": [nan, nan]}
    )
    with caplog.at_level("DEBUG", logger="sbmlsim.data"):
        DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert any(
        r.levelname == "ERROR" and "units are missing" in r.getMessage()
        for r in caplog.records
    )


def test_from_df_unit_column_ignores_missing_value() -> None:
    """The unit column gives the first unit of the rows with a value, never nan."""
    df = pd.DataFrame({"value": [float("nan"), 2.0], "unit": [float("nan"), "mM"]})
    dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert dset.uinfo["value"] == "mM"


def test_from_df_does_not_change_the_data_frame() -> None:
    """The caller's data frame keeps its values, dtypes and columns."""
    df = pd.DataFrame({"value": [1, 2000], "value_unit": ["g", "mg"]})
    before = df.copy()
    DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    pd.testing.assert_frame_equal(df, before)


def test_from_df_converts_sd_of_row_without_value() -> None:
    """The sd of a row without a value follows the unit of its row."""
    df = pd.DataFrame(
        {
            "value": [1.0, float("nan")],
            "value_sd": [0.1, 500.0],
            "value_unit": ["g", "mg"],
        }
    )
    dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert dset["value_sd"].tolist() == pytest.approx([0.1, 0.5])


def test_from_df_offset_units_raise() -> None:
    """Units with an offset cannot be converted by a factor."""
    df = pd.DataFrame({"value": [1.0, 2.0], "value_unit": ["kelvin", "degC"]})
    with pytest.raises(ValueError, match=r"offset"):
        DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))


@pytest.mark.parametrize("junk", ["xyz", "mM"])
def test_from_df_ignores_the_unit_of_an_empty_row(junk: str) -> None:
    """A row with neither a value nor an sd or se does not need a convertible unit."""
    df = pd.DataFrame(
        {
            "value": [1000.0, float("nan"), 2.0],
            "value_sd": [float("nan")] * 3,
            "value_unit": ["mg", junk, "g"],
        }
    )
    dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert dset.uinfo["value"] == "mg"
    assert dset["value"].dropna().tolist() == pytest.approx([1000.0, 2000.0])


@pytest.mark.parametrize(
    ("column", "values", "units", "match"),
    [
        # an undefined unit, after or as the first unit
        ("value", [1.0, 2.0], ["mg", "xyz"], r"'value'.*'xyz'.*not defined"),
        ("value", [1.0, 2.0], ["xyz", "mg"], r"'value'.*'xyz'.*not defined"),
        # no unit expression, a factor which is not positive
        ("value", [1.0, 2.0], ["mg", "mg + g"], r"'value'.*'mg \+ g'.*cannot be read"),
        ("value", [1.0, 2.0], ["(0*mg)", "mg"], r"'value'.*'\(0\*mg\)'.*factor 0"),
        ("value", [1.0, 2.0], ["mg", "(-2*mg)"], r"'value'.*'\(-2\*mg\)'.*factor -2"),
        ("value", [1.0, 2.0], ["(10*degC)"] * 2, r"'value'.*'\(10\*degC\)'.*offset"),
        ("value", [1.0, 2.0], ["(10*xyz)/hr"] * 2, r"'value'.*'xyz'.*not defined"),
        # values which are no numbers in a column which is converted
        ("time", ["-24|-16", "0"], ["hr", "min"], r"'time'.*\['hr', 'min'\].*number"),
        # a unit which is no string
        ("value", [1.0, 2.0], ["mg", 5], r"'value'.*\['mg', 5\].*5.*no string"),
        # the one unit of a column is read where the data is read, so an
        # undefined one and one which is no string raise there too (#653)
        ("value", [1.0, 2.0], ["xyz"] * 2, r"'value'.*'xyz'.*not defined"),
        ("value", [1.0, 2.0], [5, 5], r"'value'.*\[5\].*5.*no string"),
    ],
)
def test_from_df_unit_errors_name_the_column_and_units(
    column: str, values: list, units: list, match: str
) -> None:
    """Every unit error of a column is a ValueError naming the column and units."""
    df = pd.DataFrame({column: values, f"{column}_unit": units})
    with pytest.raises(ValueError, match=match):
        DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))


@pytest.mark.parametrize("unit", ["IU/ml", "µIU/ml", "mIU/l", "mg/IU", "IU_per_ml"])
def test_from_df_an_international_unit_is_not_defined(unit: str) -> None:
    """Data in IU is not read as a mass of insulin by the package registry (#263).

    The error says how to define an international unit.
    """
    from sbmlsim.units import ureg

    df = pd.DataFrame({"value": [1.0, 2.0], "value_unit": [unit, unit]})
    with pytest.raises(ValueError, match=rf"'value'.*'{unit}'.*not defined") as info:
        DataSet.from_df(df, ureg=ureg)
    message = str(info.value)
    assert "no international unit" in message
    assert "#263" in message
    assert 'define_unit("IU_insulin = 0.0347 * mg")' in message
    assert 'define_unit("IU = count")' in message


def test_from_df_another_unit_has_no_note_of_an_international_unit() -> None:
    """Only an undefined international unit gets the note."""
    from sbmlsim.units import ureg

    df = pd.DataFrame({"value": [1.0], "value_unit": ["cpm"]})
    with pytest.raises(ValueError, match=r"'cpm'.*not defined") as info:
        DataSet.from_df(df, ureg=ureg)
    assert "international unit" not in str(info.value)


@pytest.mark.parametrize(
    ("unit", "factor", "plain"),
    [
        # the units of PK-DB with a factor: creatinine Bauer1982, lisinopril
        # Shionoiri1990, icg Meijer1988, torasemide Barr1990, talinolol
        # Gramatte1996, a count of cells
        ("ml/min/(1.73*m^2)", 1 / 1.73, "ml/min/m^2"),
        ("micromol/(0.5*hr)", 2.0, "micromol/hr"),
        ("(10*ml)/hr", 10.0, "ml/hr"),
        ("µg/(30*cm*min)", 1 / 30, "µg/cm/min"),
        ("10^9/l", 1e9, "1/l"),
    ],
)
def test_from_df_a_unit_with_a_factor_is_read(
    unit: str, factor: float, plain: str
) -> None:
    """The factor of a unit is a number of the values, with their sd and se (#294)."""
    from sbmlsim.units import ureg

    df = pd.DataFrame(
        {"mean": [8.6, 4.0], "sd": [1.3, float("nan")], "unit": [unit, unit]}
    )
    before = df.copy()
    dset = DataSet.from_df(df, ureg=ureg)
    pd.testing.assert_frame_equal(df, before)
    assert dset["mean"].tolist() == pytest.approx([8.6 * factor, 4.0 * factor])
    assert dset["mean_sd"].tolist()[0] == pytest.approx(1.3 * factor)
    assert dset.get_quantity("mean").to(plain).magnitude.tolist() == pytest.approx(
        [8.6 * factor, 4.0 * factor]
    )
    assert set(dset["mean_unit"]) == {dset.uinfo["mean"]}
    assert ureg.Quantity(1.0, dset.uinfo["mean"]) == ureg.Quantity(1.0, plain)


def test_from_df_a_unit_with_a_factor_among_other_units() -> None:
    """A factor is converted as another unit of the column (#294)."""
    from sbmlsim.units import ureg

    first = DataSet.from_df(
        pd.DataFrame(
            {"value": [1.0, 2.0, 3.0], "value_unit": ["ml/hr", "(10*ml)/hr", "l/hr"]}
        ),
        ureg=ureg,
    )
    # the unit of the column is the first unit, as without a factor
    assert first.uinfo["value"] == "ml/hr"
    assert first["value"].tolist() == pytest.approx([1.0, 20.0, 3000.0])
    factor_first = DataSet.from_df(
        pd.DataFrame(
            {"value": [1.0, 2.0, 3.0], "value_unit": ["(10*ml)/hr", "ml/hr", "l/hr"]}
        ),
        ureg=ureg,
    )
    assert factor_first["value"].tolist() == pytest.approx([10.0, 2.0, 3000.0])
    assert factor_first.get_quantity("value").to("ml/hr").magnitude.tolist() == (
        pytest.approx([10.0, 2.0, 3000.0])
    )


def test_from_df_a_factor_scales_the_range_of_a_row() -> None:
    """The range of a row is in the unit of the row, cv is relative (#294)."""
    from sbmlsim.units import ureg

    df = pd.DataFrame(
        {
            "median": [8.6],
            "min": [6.0],
            "max": [12.0],
            "cv": [10.0],
            "unit": ["micromol/(0.5*hr)"],
        }
    )
    dset = DataSet.from_df(df, ureg=ureg)
    assert dset["median"].tolist() == pytest.approx([17.2])
    assert dset["min"].tolist() == pytest.approx([12.0])
    assert dset["max"].tolist() == pytest.approx([24.0])
    assert dset["cv"].tolist() == [10.0]
    units = DataSet.from_df(
        pd.DataFrame(
            {
                "value": [8.6],
                "value_min": [6.0],
                "value_max": [12.0],
                "value_unit": ["micromol/(0.5*hr)"],
            }
        ),
        ureg=ureg,
    )
    assert units["value"].tolist() == pytest.approx([17.2])
    assert units["value_min"].tolist() == pytest.approx([12.0])
    assert units["value_max"].tolist() == pytest.approx([24.0])


def test_from_df_the_range_of_a_row_is_converted_once() -> None:
    """The numbers of a row of a unit column are converted together, once (#294).

    `min`, `max`, `sd` and `se` are shared by the mean, the value and the
    median of a row, which all get the unit of the column.
    """
    df = pd.DataFrame(
        {
            "mean": [1.0, 2000.0, float("nan")],
            "median": [1.0, 2000.0, float("nan")],
            "value": [float("nan"), float("nan"), 3000.0],
            "sd": [0.1, 100.0, float("nan")],
            "min": [0.5, 1500.0, float("nan")],
            "max": [1.5, 2500.0, float("nan")],
            "cv": [5.0, 5.0, float("nan")],
            "unit": ["g", "mg", "mg"],
        }
    )
    dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))
    assert dset.uinfo["mean"] == dset.uinfo["median"] == dset.uinfo["value"] == "g"
    assert dset["mean"].tolist() == pytest.approx([1.0, 2.0, float("nan")], nan_ok=True)
    assert dset["median"].tolist() == pytest.approx(
        [1.0, 2.0, float("nan")], nan_ok=True
    )
    assert dset["value"].tolist() == pytest.approx(
        [float("nan"), float("nan"), 3.0], nan_ok=True
    )
    assert dset["mean_sd"].tolist() == pytest.approx(
        [0.1, 0.1, float("nan")], nan_ok=True
    )
    assert dset["min"].tolist() == pytest.approx([0.5, 1.5, float("nan")], nan_ok=True)
    assert dset["max"].tolist() == pytest.approx([1.5, 2.5, float("nan")], nan_ok=True)
    assert dset["cv"].tolist() == pytest.approx([5.0, 5.0, float("nan")], nan_ok=True)
    units = DataSet.from_df(
        pd.DataFrame(
            {
                "value": [1.0, 2000.0],
                "value_min": [0.5, 1500.0],
                "value_max": [1.5, 2500.0],
                "value_unit": ["g", "mg"],
            }
        ),
        ureg=UnitRegistry(on_redefinition="ignore"),
    )
    assert units["value_min"].tolist() == pytest.approx([0.5, 1.5])
    assert units["value_max"].tolist() == pytest.approx([1.5, 2.5])


def test_from_df_uses_the_registry_of_the_package_by_default() -> None:
    """A dataset needs no registry: it reads its units with the one of sbmlsim."""
    from sbmlsim.units import ureg

    dset = DataSet.from_df(pd.DataFrame({"cp": [1.0]}), udict={"cp": "ng/ml"})
    assert dset.uinfo.ureg is ureg
    assert dset.get_quantity("cp").to("µg/l").magnitude[0] == pytest.approx(1.0)


def test_evaluate_function_uses_the_registry_of_the_package_by_default() -> None:
    """A function of data is evaluated in the registry of the package by default."""
    import xarray as xr

    from sbmlsim.data import evaluate_function

    y = xr.DataArray([1.0, 2.0], dims="time", attrs={"units": "mM"})
    result = evaluate_function("2 * y", {"y": y})
    assert list(result.values) == [2.0, 4.0]


@pytest.mark.parametrize(
    ("data", "udict", "columns"),
    [
        # the units of udict follow their quantity
        (
            {"time": [1.0], "cp": [2.0], "cp_sd": [0.5]},
            {"time": "hr", "cp": "ng/ml"},
            ["time", "time_unit", "cp", "cp_sd", "cp_unit"],
        ),
        # unit columns before their quantity and uncertainties scattered
        (
            {
                "cp_unit": ["ng/ml"],
                "cp_se": [0.1],
                "label": ["a"],
                "time_unit": ["hr"],
                "cp": [2.0],
                "time": [1.0],
                "cp_sd": [0.5],
            },
            None,
            ["label", "cp", "cp_sd", "cp_se", "cp_unit", "time", "time_unit"],
        ),
        # the unit of the statistics of a row follows them, sd and se of the mean
        (
            {
                "time": [1.0],
                "time_unit": ["hr"],
                "mean": [2.0],
                "unit": ["mg/l"],
                "sd": [0.5],
                "cv": [0.25],
            },
            None,
            ["time", "time_unit", "mean", "mean_sd", "mean_unit", "cv"],
        ),
    ],
)
def test_from_df_a_quantity_is_followed_by_its_uncertainty_and_unit(
    data: dict, udict: dict | None, columns: list[str]
) -> None:
    """Every quantity is followed by the columns of its uncertainty, then its unit."""
    dset = DataSet.from_df(pd.DataFrame(data), udict=udict)
    assert list(dset.columns) == columns


def test_from_df_the_unit_is_the_unit_of_the_geometric_mean() -> None:
    """The geometric SD is a factor: dimensionless and never converted."""
    df = pd.DataFrame(
        {
            "time": [1.0, 2.0],
            "time_unit": ["hr", "hr"],
            "gmean": [1.0, 500.0],
            "gsd": [1.5, 1.6],
            "gcv": [0.4, 0.5],
            "unit": ["mg/l", "µg/l"],
        }
    )
    dset = DataSet.from_df(df)
    assert dset.uinfo["gmean"] == "mg/l"
    assert dset.uinfo["gsd"] == "dimensionless"
    assert "gcv" not in dset.uinfo
    assert dset["gmean"].tolist() == pytest.approx([1.0, 0.5])
    assert dset["gsd"].tolist() == [1.5, 1.6]
    assert dset["gcv"].tolist() == [0.4, 0.5]
    assert dset["gmean_unit"].tolist() == ["mg/l", "mg/l"]


def test_from_df_the_statistics_of_a_row_get_one_unit() -> None:
    """A mean and a geometric mean of a table are converted in one pass."""
    df = pd.DataFrame(
        {"mean": [2.0, None], "gmean": [None, 3000.0], "unit": ["mg/l", "µg/l"]}
    )
    dset = DataSet.from_df(df)
    assert dset.uinfo["mean"] == dset.uinfo["gmean"] == "mg/l"
    assert dset["gmean"].tolist()[1] == pytest.approx(3.0)


def test_from_df_a_geometric_mean_with_a_unit_column_keeps_it() -> None:
    df = pd.DataFrame(
        {"mean": [1.0], "gmean": [2.0], "gmean_unit": ["ng/ml"], "unit": ["mg/l"]}
    )
    dset = DataSet.from_df(df)
    assert dset.uinfo["mean"] == "mg/l"
    assert dset.uinfo["gmean"] == "ng/ml"
    assert dset["gmean"].tolist() == [2.0]


def test_from_df_a_geometric_sd_with_a_unit_column_keeps_it() -> None:
    df = pd.DataFrame({"gsd": [1.5], "gsd_unit": ["percent"]})
    assert DataSet.from_df(df).uinfo["gsd"] == "percent"


@pytest.mark.parametrize(
    ("unit", "renamed"),
    [
        ("IU/ml", "IU_x/ml"),
        ("IU/mL", "IU_x/mL"),
        ("µIU/ml", "µIU_x/ml"),
        ("μIU/ml", "μIU_x/ml"),
        ("mIU/l", "mIU_x/l"),
        ("IU", "IU_x"),
        ("IU/(ml*hr)", "IU_x/(ml*hr)"),
        ("IU_per_ml", "IU_per_ml"),
        ("2IU", "2IU"),
        ("mg/IUx", "mg/IUx"),
        ("ng/ml", "ng/ml"),
    ],
)
def test_units_are_renamed_where_they_are_units(unit: str, renamed: str) -> None:
    df = pd.DataFrame({"unit": [unit], "mean_unit": [unit], "label": ["IU"]})
    assert rename_units(df, {"IU": "IU_x"}) is df
    assert df["unit"].tolist() == [renamed]
    assert df["mean_unit"].tolist() == [renamed]
    assert df["label"].tolist() == ["IU"]


def test_a_missing_unit_stays_missing() -> None:
    df = pd.DataFrame({"unit": ["IU/ml", None]})
    rename_units(df, {"IU": "IU_x"})
    assert df["unit"].tolist()[0] == "IU_x/ml"
    assert pd.isna(df["unit"].tolist()[1])


def test_without_names_nothing_is_renamed() -> None:
    df = pd.DataFrame({"unit": ["IU/ml"]})
    assert rename_units(df, {}) is df
    assert df["unit"].tolist() == ["IU/ml"]


def test_renamed_units_of_the_data_are_read_with_their_definition() -> None:
    """The international unit of the data gets the name of its substance."""
    from sbmlsim.units import define_unit

    name = define_unit("IU_sbmlsim_test_data = 0.5 * mg")
    df = rename_units(pd.DataFrame({"mean": [2.0], "unit": ["µIU/ml"]}), {"IU": name})
    dset = DataSet.from_df(df)
    assert dset.uinfo["mean"] == f"µ{name}/ml"
    assert dset.get_quantity("mean").to("ng/ml").magnitude == pytest.approx([1.0])


def test_from_df_a_unit_the_caller_gives_wins_over_dimensionless() -> None:
    """A unit of `udict` is kept, and the caller's dictionary is not changed."""
    df = pd.DataFrame({"gsd": [1.5], "count": [10], "mean": [1.0], "unit": ["mg/l"]})
    udict = {"gsd": "percent"}
    dset = DataSet.from_df(df, udict=udict)
    assert dset.uinfo["gsd"] == "percent"
    assert dset["gsd_unit"].tolist() == ["percent"]
    assert dset.uinfo["count"] == "dimensionless"
    assert udict == {"gsd": "percent"}


def test_from_df_an_empty_geometric_mean_gets_the_unit_of_the_row() -> None:
    """As an empty mean, an empty geometric mean of a table gets a unit column."""
    df = pd.DataFrame(
        {"mean": [1.0, 2.0], "gmean": [None, None], "unit": ["mg/l", "mg/l"]}
    )
    dset = DataSet.from_df(df)
    assert dset.uinfo["gmean"] == "mg/l"
    assert dset["gmean_unit"].tolist() == ["mg/l", "mg/l"]
    assert dset["gmean"].isna().all()


def test_the_distinct_units_of_a_column_keep_their_order() -> None:
    """`_column_units` is the units of the rows which carry one (#653)."""
    from sbmlsim.data import _column_units

    assert _column_units(pd.Series(["mg", "g", "mg", "g"])) == ("mg", "g")
    assert _column_units(pd.Series(["g", "mg"])) == ("g", "mg")
    assert _column_units(pd.Series(["mg", "mg"])) == ("mg",)
    # a row without a unit carries none, whichever of the missing values it is
    assert _column_units(pd.Series([float("nan"), "mg", None])) == ("mg",)
    assert _column_units(pd.Series([float("nan"), float("nan")])) == ()
    assert _column_units(pd.Series([], dtype=object)) == ()
    # the values are python objects, so a message names `5` and not `np.int64(5)`
    assert _column_units(pd.Series([5, 5])) == (5,)


#: the frames the one unit answer of `_unify_units` is compared with its full
#: path on, see `test_a_column_of_one_unit_is_answered_as_the_full_path`
_ONE_UNIT_FRAMES: dict[str, dict[str, list]] = {
    "a value column": {"value": [1.0, 2.0], "value_unit": ["mg", "mg"]},
    "with its errors": {
        "value": [1.0, 2.0],
        "value_sd": [0.1, float("nan")],
        "value_se": [float("nan"), 0.2],
        "value_min": [0.9, 1.8],
        "value_max": [1.1, 2.2],
        "value_unit": ["mg", "mg"],
    },
    "a row without a value": {
        "value": [1.0, float("nan")],
        "value_sd": [float("nan"), 0.5],
        "value_unit": ["mg", "mg"],
    },
    "no row with a value": {
        "value": [float("nan"), float("nan")],
        "value_sd": [0.1, 0.2],
        "value_unit": ["mg", "mg"],
    },
    "a row without a unit": {
        "value": [1.0, 2.0, 3.0],
        "value_unit": ["mg", None, "mg"],
    },
    "no row with a unit": {
        "value": [1.0, 2.0],
        "value_unit": [None, float("nan")],
    },
    "an empty row": {
        "value": [1.0, float("nan")],
        "value_sd": [float("nan"), float("nan")],
        "value_unit": ["mg", "mg"],
    },
    "a unit with a factor": {"value": [1.0, 2.0], "value_unit": ["(10*ml)/hr"] * 2},
    "the statistics of a row": {
        "mean": [1.0, 2.0],
        "sd": [0.1, 0.2],
        "count": [4, 5],
        "unit": ["mg", "mg"],
    },
    "several units": {
        "value": [1.0, 2.0, 3.0],
        "value_unit": ["mg", "g", "mg"],
    },
}


@pytest.mark.parametrize("name", list(_ONE_UNIT_FRAMES))
def test_a_column_of_one_unit_is_answered_as_the_full_path(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one unit answer gives the dataset the masks of the full path give (#653).

    The answer is taken when a column carries exactly one unit, and nothing
    after it reads the units it was given, so doubling them is the full path
    and no other change.
    """
    from sbmlsim import data as data_module

    columns = _ONE_UNIT_FRAMES[name]
    ureg = UnitRegistry(on_redefinition="ignore")
    answered = DataSet.from_df(pd.DataFrame(columns), ureg=ureg)
    units = data_module._column_units
    with monkeypatch.context() as patched:
        patched.setattr(data_module, "_column_units", lambda column: units(column) * 2)
        full = DataSet.from_df(pd.DataFrame(columns), ureg=ureg)

    pd.testing.assert_frame_equal(answered, full)
    assert answered.uinfo.udict == full.uinfo.udict


def test_a_column_of_one_unit_leaves_the_frame_as_it_is() -> None:
    """Nothing is converted, so the rows keep the unit they were written with."""
    df = pd.DataFrame({"value": [1.0, 2.0], "value_unit": ["mg", "mg"]})
    before = df.copy()
    dset = DataSet.from_df(df, ureg=UnitRegistry(on_redefinition="ignore"))

    pd.testing.assert_frame_equal(df, before)
    assert dset.uinfo["value"] == "mg"
    assert dset["value"].tolist() == pytest.approx([1.0, 2.0])
    assert dset["value_unit"].tolist() == ["mg", "mg"]


def test_multi_unit_groups_keep_their_rows_and_uncertainty() -> None:
    """The packed buffers can have nonconsecutive rows and duplicate index labels."""
    source = pd.DataFrame(
        {
            "mean": [1.0, 2000.0, 0.003, None, 4.0, 5000.0],
            "sd": [0.1, 200.0, 0.0003, 0.0007, 0.4, 500.0],
            "unit": ["mg", "ug", "g", "g", "mg", "ug"],
        },
        index=[1, 4, 4, 5, 6, 9],
    )
    data = DataSet.from_df(source)
    assert data.index.equals(source.index)
    assert data["mean"].dropna().tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0])
    assert data["mean_sd"].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.7, 0.4, 0.5])
    assert data["mean_unit"].tolist() == ["mg"] * 6
    assert source["unit"].tolist() == ["mg", "ug", "g", "g", "mg", "ug"]
