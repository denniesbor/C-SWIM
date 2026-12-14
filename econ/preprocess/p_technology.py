"""
Production Technology Matrix Generator for Economic Analysis
Authors: Dennies Bor & Edward Oughton

Aggregates the BEA sector-level Use and Supply tables into the 10-sector
scheme used across c-swim, then derives the industry by industry direct
requirements matrix (A), gross output vector (X), value added components,
and final demand components.

The Use table is commodity by industry, so it cannot be read as A directly.
The Supply table gives the market share matrix D, the share of each
commodity's purchaser price output produced by each domestic industry, with
trade and transport margins moved onto the commodities they are charged on.
Under the industry technology assumption A = D B and f = D e, where B is the
Use table divided by industry output and e is final demand by commodity.
Gross output then closes: X = A X + f.

The Use table is fetched from the BEA InputOutput API (TableID 258) by
fetch_bea_use_table. The Supply table must come from the same BEA release
and sit next to it as supply_tables.csv.
"""

import numpy as np
import pandas as pd

from configs import setup_logger, get_data_dir
from econ.preprocess.fetch_bea_census import fetch_bea_use_table, DEFAULT_YEAR

logger = setup_logger("Production Technology Builder")
DATA_LOC = get_data_dir(econ=True)
TABLES_DIR = DATA_LOC / "supply_use_tables"

# Sector aggregation: maps c-swim 10-sector labels to the BEA sector codes
# that appear as both row and column codes in the Use table.
SECTOR_GROUPS = {
    "AGR": ["11"],
    "MINING": ["21"],
    "UTIL_CONST": ["22", "23"],
    "MANUF": ["31G"],
    "TRADE_TRANSP": ["42", "44RT", "48TW"],
    "INFO": ["51"],
    "FIRE": ["FIRE"],
    "PROF_OTHER": ["PROF", "81"],
    "EDUC_ENT": ["6", "7"],
    "G": ["G"],
}

VALUE_ADDED_ROWS = ["V001", "V003", "T00OTOP", "T00OSUB"]
FINAL_DEMAND_COLUMNS = ["F010", "F100", "F020", "F030", "F040"]
# Scrap and noncomparable imports are commodities without an industry of their own.
SUPPLY_EXTRA_COMMODITIES = ["Used", "Other"]
# Supply table margin columns and the commodities whose output they carry.
MARGIN_COLUMNS = {"Trade": ["42", "44RT"], "Trans": ["48TW"]}
SUPPLY_NAME_COLUMN = "Commodities/Industries"
CLOSURE_TOLERANCE = 1e-6
MARGIN_NETTING_TOLERANCE = 1e-4
MATCHED_TOTAL_TOLERANCE = 0.5


def preprocess_use_table(file_path):
    """Load the Use table CSV produced by fetch_bea_use_table and convert
    values from $ millions to $ billions to match the rest of the pipeline.
    """
    data = pd.read_csv(file_path, index_col=0)
    data = data.apply(pd.to_numeric, errors="coerce").fillna(0)

    return data  # Left in millions for now


def preprocess_supply_table(file_path) -> pd.DataFrame:
    """Load the BEA Supply table CSV in $ millions, indexed by commodity code.

    Accepts the BEA download layout, which carries a name row and a name
    column without codes and writes structural zeros as "---".
    """
    raw = pd.read_csv(file_path, index_col=0, dtype=str)
    raw = raw[raw.index.notna()]
    raw.index = raw.index.map(lambda code: str(code).strip())
    raw = raw[raw.index != ""]
    if SUPPLY_NAME_COLUMN in raw.columns:
        raw = raw.drop(columns=SUPPLY_NAME_COLUMN)

    stripped = raw.apply(lambda column: column.str.strip())
    data = stripped.mask(stripped.eq("---"), "0").apply(pd.to_numeric, errors="coerce")
    if data.isna().any().any():
        row, column = data.isna().stack().loc[lambda cells: cells].index[0]
        raise ValueError(
            f"Supply table {file_path} has a missing or nonnumeric value "
            f"at row {row!r}, column {column!r}"
        )
    return data


def _aggregate_rows(frame):
    code2grp = {code: group for group, codes in SECTOR_GROUPS.items() for code in codes}
    return (
        frame.rename(index=code2grp)
        .groupby(level=0)
        .sum()
        .reindex(list(SECTOR_GROUPS))
    )


def _aggregate_columns(frame):
    return _aggregate_rows(frame.T).T


def _require_matched_release(U, S, commodities) -> None:
    """Total supply and total use of a commodity are one published number
    within a BEA release. A difference means the tables are not a pair."""
    missing = [
        name
        for name, table, column in (("Use", U, "T019"), ("Supply", S, "T016"))
        if column not in table.columns
    ]
    if missing:
        raise ValueError(f"Commodity total column is missing from tables: {missing}")
    missing_rows = sorted(set(commodities) - set(S.index))
    if missing_rows:
        raise ValueError(f"Supply table is missing commodity rows: {missing_rows}")

    difference = (S.loc[commodities, "T016"] - U.loc[commodities, "T019"]).abs()
    worst = difference.idxmax()
    if difference.loc[worst] > MATCHED_TOTAL_TOLERANCE:
        raise ValueError(
            "Supply and Use tables are not from the same BEA release: commodity "
            f"{worst} has total supply {S.loc[worst, 'T016']:.0f} and total use "
            f"{U.loc[worst, 'T019']:.0f} ($ millions). Replace supply_tables.csv "
            "with the Supply table published with this Use table."
        )


def build_market_shares(
    S: pd.DataFrame,
    commodities: list[str],
    industries: list[str],
    industry_output: pd.Series,
    commodity_output: pd.Series,
) -> pd.DataFrame:
    """Industry by commodity market shares D at purchaser prices.

    Each column gives the share of a commodity's purchaser price output that
    is produced by each domestic industry. Trade and transport margins leave
    their own commodity rows and land on the commodities they are charged on,
    in proportion to every industry's production of the margin commodity, so
    secondary producers keep their part. Imports and product taxes are not
    attributed to any industry. Rows are scaled so that attributed output
    equals the Use table industry output.
    """
    missing_columns = sorted((set(industries) | set(MARGIN_COLUMNS)) - set(S.columns))
    if missing_columns:
        raise ValueError(f"Supply table is missing columns: {missing_columns}")

    make = S.loc[commodities, industries].astype(float)
    if (make < 0).any().any():
        raise ValueError("Supply table make block contains negative entries")
    attributed = make.T.copy()

    for column, margin_commodities in MARGIN_COLUMNS.items():
        margin = S.loc[commodities, column].astype(float)
        if float(margin.abs().sum()) == 0.0:
            continue
        # A margin commodity's own row carries its margin output as a negative
        # entry because the purchaser price table books it on the goods rows.
        own_output = {code: -float(margin.loc[code]) for code in margin_commodities}
        if any(value < 0 for value in own_output.values()):
            raise ValueError(f"{column} margin on its own commodity must be nonpositive")
        unexpected = margin[(margin < 0) & ~margin.index.isin(margin_commodities)]
        if not unexpected.empty:
            raise ValueError(f"Unexpected negative {column} margins: {unexpected.index.tolist()}")
        total_own = sum(own_output.values())
        if total_own <= 0:
            raise ValueError(f"{column} margin commodities have no margin output")
        if abs(float(margin.sum())) > MARGIN_NETTING_TOLERANCE * total_own:
            raise ValueError(
                f"{column} margins do not net to zero across commodities: "
                f"{float(margin.sum()):.6g}"
            )

        producer_output = pd.Series(0.0, index=industries)
        for code, amount in own_output.items():
            if amount == 0:
                continue
            production = make.loc[code]
            total_production = float(production.sum())
            if amount > total_production:
                raise ValueError(f"{column} margin for {code} exceeds its domestic production")
            fraction = amount / total_production
            attributed.loc[:, code] -= production * fraction
            producer_output += production * fraction

        positive_margin = margin.clip(lower=0.0)
        total_positive = float(positive_margin.sum())
        if total_positive <= 0:
            raise ValueError(f"{column} margins have no positive destinations")
        # BEA entries are rounded. Redistribute exactly the removed amount.
        attributed += pd.DataFrame(
            np.outer(producer_output, positive_margin / total_positive),
            index=industries,
            columns=commodities,
        )

    if (attributed < 0).any().any():
        raise ValueError("Margin adjustment produced negative domestic supply")

    basic_output = attributed.sum(axis=1)
    if (basic_output <= 0).any():
        invalid = basic_output[basic_output <= 0].index.tolist()
        raise ValueError(f"Supply table attributes no output to industries {invalid}")
    rescale = industry_output.reindex(industries).astype(float) / basic_output
    scaled = attributed.mul(rescale, axis=0)

    output = commodity_output.reindex(commodities).astype(float)
    zero_output = output <= 0
    if zero_output.any():
        unattributable = scaled.loc[:, zero_output].abs().sum(axis=0) > 0
        if unattributable.any():
            invalid = unattributable[unattributable].index.tolist()
            raise ValueError(f"Commodities {invalid} have domestic supply but no Use table output")
    D = scaled.div(output.where(~zero_output, 1.0), axis=1)
    D.loc[:, zero_output] = 0.0

    logger.info(
        "Market shares: minimum %s, industry output rescale %s to %s",
        f"{float(D.to_numpy().min()):.6g}",
        f"{float(rescale.min()):.6f}",
        f"{float(rescale.max()):.6f}",
    )
    return D


def _require_closure(A_big, X_big, FD_big) -> None:
    residual = X_big - (A_big.to_numpy(float) @ X_big.to_numpy(float) + FD_big.sum(axis=1))
    worst = residual.abs().idxmax()
    tolerance = CLOSURE_TOLERANCE * float(X_big.sum())
    if abs(float(residual.loc[worst])) > tolerance:
        raise ValueError(
            "Technology table does not close: X - (A X + f) is "
            f"{float(residual.loc[worst]):.6g} for {worst}, tolerance {tolerance:.6g}"
        )
    logger.info(
        "Closure residual X - (A X + f): max abs %s $ millions of %s total output",
        f"{abs(float(residual.loc[worst])):.3g}",
        f"{float(X_big.sum()):.0f}",
    )


def create_production_technology(use_table_path, output_dir=None, supply_table_path=None):
    """Build the 10-sector industry by industry A matrix, gross output vector,
    value added, and final demand components from the Use and Supply tables.
    """
    if output_dir is None:
        output_dir = DATA_LOC / "10sector"
    if supply_table_path is None:
        supply_table_path = TABLES_DIR / "supply_tables.csv"

    U = preprocess_use_table(use_table_path)
    S = preprocess_supply_table(supply_table_path)

    codes = [code for group in SECTOR_GROUPS.values() for code in group]
    commodities = codes + [row for row in SUPPLY_EXTRA_COMMODITIES if row in U.index]
    _require_matched_release(U, S, commodities)

    use_block = U.loc[commodities, codes].astype(float)
    demand_block = U.loc[commodities, FINAL_DEMAND_COLUMNS].astype(float)
    industry_output = U.loc["T018", codes].astype(float)
    # Commodity output from the Use table's own balance, so that
    # D (U 1 + e) equals industry output exactly after the rescale.
    commodity_output = use_block.sum(axis=1) + demand_block.sum(axis=1)

    D = build_market_shares(S, commodities, codes, industry_output, commodity_output)

    # Industry by industry transactions and final demand by producing industry.
    U_big = _aggregate_columns(_aggregate_rows(D @ use_block)).rename_axis(U.index.name)
    X_big = _aggregate_rows(industry_output)
    A_big = U_big.div(X_big, axis=1)

    # Value added components: compensation, taxes, gross operating surplus.
    VA_big = _aggregate_columns(U.loc[VALUE_ADDED_ROWS, codes])

    # Final demand components: PCE, government, investment, inventory, exports.
    FD_big = _aggregate_rows(D @ demand_block).rename_axis(U.index.name)

    _require_closure(A_big, X_big, FD_big)

    output_dir.mkdir(parents=True, exist_ok=True)
    A_big.to_csv(output_dir / "direct_requirements.csv")
    X_big.to_csv(output_dir / "gross_output.csv", header=[str(DEFAULT_YEAR)])
    VA_big.to_csv(output_dir / "value_added.csv")
    FD_big.to_csv(output_dir / "final_demand.csv")
    VA_big.sum(axis=0).to_csv(
        output_dir / "total_value_added.csv", header=[str(DEFAULT_YEAR)]
    )
    U_big.sum(axis=0).to_csv(
        output_dir / "total_intermediate_use.csv", header=[str(DEFAULT_YEAR)]
    )

    logger.info(f"10-sector matrices saved to {output_dir}")
    return A_big, X_big, VA_big, FD_big


if __name__ == "__main__":
    use_table_fp = fetch_bea_use_table(year=DEFAULT_YEAR)

    A_big, X_big, VA_big, FD_big = create_production_technology(use_table_fp)

    logger.info(f"Number of sectors: {len(A_big)}")
    logger.info(f"GDP (total value added): {VA_big.sum().sum():.1f} million dollars")
