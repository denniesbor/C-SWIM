"""
Role: Tests for the 10-sector technology table construction
Description: Checks that the industry by industry table built from the Use and
    Supply tables closes, keeps market shares nonnegative when secondary
    producers supply margin services, and rejects inconsistent source tables.
Author: Bor
"""

import numpy as np
import pandas as pd
import pytest

from econ.preprocess.p_technology import FINAL_DEMAND_COLUMNS
from econ.preprocess.p_technology import MARGIN_COLUMNS
from econ.preprocess.p_technology import SECTOR_GROUPS
from econ.preprocess.p_technology import SUPPLY_EXTRA_COMMODITIES
from econ.preprocess.p_technology import build_market_shares
from econ.preprocess.p_technology import create_production_technology
from econ.preprocess.p_technology import preprocess_supply_table

CODES = [code for group in SECTOR_GROUPS.values() for code in group]
COMMODITIES = CODES + SUPPLY_EXTRA_COMMODITIES


def _supply_table() -> pd.DataFrame:
    """Retail services are partly made by FIRE, and the retail margin is larger
    than the retail industry's own production of them."""
    supply = pd.DataFrame(0.0, index=COMMODITIES, columns=CODES + list(MARGIN_COLUMNS))
    for code in CODES:
        supply.loc[code, code] = 100.0
    supply.loc["44RT", "44RT"] = 90.0
    supply.loc["44RT", "FIRE"] = 20.0
    supply.loc["31G", "Trade"] = 150.0
    supply.loc["42", "Trade"] = -50.0
    supply.loc["44RT", "Trade"] = -100.0
    supply["T016"] = supply[CODES].sum(axis=1) + supply[list(MARGIN_COLUMNS)].sum(axis=1)
    return supply


def _use_table(supply: pd.DataFrame) -> pd.DataFrame:
    rows = COMMODITIES + ["V001", "V003", "T00OTOP", "T00OSUB", "T018"]
    use = pd.DataFrame(0.0, index=rows, columns=CODES + ["T001"] + FINAL_DEMAND_COLUMNS + ["T019"])
    for code in CODES:
        use.loc[code, code] = 10.0
    use["T001"] = use[CODES].sum(axis=1)
    use.loc[COMMODITIES, "F010"] = supply["T016"] - use.loc[COMMODITIES, "T001"]
    use.loc[COMMODITIES, "T019"] = supply["T016"]
    use.loc["T018", CODES] = supply[CODES].sum(axis=0)
    use.loc["V001", CODES] = use.loc["T018", CODES] - use.loc[COMMODITIES, CODES].sum(axis=0)
    return use


def _write(tmp_path, use: pd.DataFrame, supply: pd.DataFrame):
    use_path = tmp_path / "use_tables.csv"
    supply_path = tmp_path / "supply_tables.csv"
    use.rename_axis("Commodities/Industries").to_csv(use_path)
    supply.rename_axis("Commodities/Industries").to_csv(supply_path)
    return use_path, supply_path


def test_table_closes_and_keeps_downstream_file_layout(tmp_path) -> None:
    supply = _supply_table()
    use_path, supply_path = _write(tmp_path, _use_table(supply), supply)

    A, X, VA, FD = create_production_technology(
        use_path, output_dir=tmp_path / "10sector", supply_table_path=supply_path
    )

    residual = X - (A.to_numpy() @ X.to_numpy() + FD.sum(axis=1))
    assert residual.abs().max() < 1e-9
    assert list(A.index) == list(A.columns) == list(SECTOR_GROUPS)
    assert list(FD.columns) == FINAL_DEMAND_COLUMNS
    assert (A >= 0).all().all()
    assert sorted(path.name for path in (tmp_path / "10sector").iterdir()) == [
        "direct_requirements.csv",
        "final_demand.csv",
        "gross_output.csv",
        "total_intermediate_use.csv",
        "total_value_added.csv",
        "value_added.csv",
    ]


def test_margin_larger_than_own_industry_production_keeps_shares_nonnegative() -> None:
    supply = _supply_table()
    use = _use_table(supply)
    commodity_output = use.loc[COMMODITIES, CODES].sum(axis=1) + use.loc[
        COMMODITIES, FINAL_DEMAND_COLUMNS
    ].sum(axis=1)

    shares = build_market_shares(
        supply, COMMODITIES, CODES, use.loc["T018", CODES], commodity_output
    )

    assert shares.to_numpy().min() >= 0
    assert shares.loc["FIRE", "31G"] > 0
    np.testing.assert_allclose(
        shares.to_numpy() @ commodity_output.to_numpy(), use.loc["T018", CODES].to_numpy(float)
    )


def test_trade_margins_move_final_demand_from_goods_to_trade(tmp_path) -> None:
    supply = _supply_table()
    use_path, supply_path = _write(tmp_path, _use_table(supply), supply)

    _, _, _, FD = create_production_technology(
        use_path, output_dir=tmp_path / "10sector", supply_table_path=supply_path
    )

    commodity_demand = pd.read_csv(use_path, index_col=0)["F010"]
    assert FD.loc["MANUF", "F010"] < commodity_demand.loc["31G"]
    assert FD.loc["TRADE_TRANSP", "F010"] > commodity_demand.loc[["42", "44RT", "48TW"]].sum()


def test_supply_and_use_tables_from_different_releases_are_rejected(tmp_path) -> None:
    supply = _supply_table()
    use = _use_table(supply)
    supply.loc["FIRE", "T016"] += 5.0
    use_path, supply_path = _write(tmp_path, use, supply)

    with pytest.raises(ValueError, match="not from the same BEA release"):
        create_production_technology(
            use_path, output_dir=tmp_path / "10sector", supply_table_path=supply_path
        )


def test_margins_that_do_not_net_to_zero_are_rejected(tmp_path) -> None:
    supply = _supply_table()
    supply.loc["31G", "Trade"] = 120.0
    supply["T016"] = supply[CODES].sum(axis=1) + supply[list(MARGIN_COLUMNS)].sum(axis=1)
    use_path, supply_path = _write(tmp_path, _use_table(supply), supply)

    with pytest.raises(ValueError, match="do not net to zero"):
        create_production_technology(
            use_path, output_dir=tmp_path / "10sector", supply_table_path=supply_path
        )


def test_supply_loader_reads_bea_download_layout_and_rejects_bad_cells(tmp_path) -> None:
    path = tmp_path / "supply_tables.csv"
    path.write_text(
        ",Commodities/Industries,11,21,Trade\n"
        ",Name,Agriculture,Mining,Trade margins\n"
        "11,Agriculture,1000,---,5\n"
        "21,Mining,---,2000,-5\n"
        ",,,,\n"
    )

    loaded = preprocess_supply_table(path)

    assert list(loaded.index) == ["11", "21"]
    assert list(loaded.columns) == ["11", "21", "Trade"]
    assert loaded.loc["11", "21"] == 0.0
    assert loaded.loc["21", "Trade"] == -5.0

    path.write_text("Commodities/Industries,11\n11,unknown\n")
    with pytest.raises(ValueError, match="missing or nonnumeric"):
        preprocess_supply_table(path)
