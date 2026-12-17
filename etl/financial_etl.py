"""
Financial Statement Data Loader

Imports BS (재무상태표), PL (손익계산서) and CF (현금흐름표) DART archives into
financial_vintages: one dated observation per stock, period, archive and metric.
Only the five metrics the model reads are stored.
"""

import sqlite3
import pandas as pd
import zipfile
import io
import re
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


# ============================================
# Item Code Mapping (ifrs_ → ifrs-full_)
# ============================================
ITEM_CODE_MAPPING = {
    # Balance Sheet
    'ifrs_Assets': 'ifrs-full_Assets',
    'ifrs_Equity': 'ifrs-full_Equity',
    'ifrs_Liabilities': 'ifrs-full_Liabilities',
    'ifrs_CurrentAssets': 'ifrs-full_CurrentAssets',
    'ifrs_CurrentLiabilities': 'ifrs-full_CurrentLiabilities',
    'ifrs_NoncurrentAssets': 'ifrs-full_NoncurrentAssets',
    'ifrs_NoncurrentLiabilities': 'ifrs-full_NoncurrentLiabilities',
    'ifrs_CashAndCashEquivalents': 'ifrs-full_CashAndCashEquivalents',
    'ifrs_Inventories': 'ifrs-full_Inventories',
    'ifrs_PropertyPlantAndEquipment': 'ifrs-full_PropertyPlantAndEquipment',
    'ifrs_RetainedEarnings': 'ifrs-full_RetainedEarnings',
    'ifrs_IssuedCapital': 'ifrs-full_IssuedCapital',

    # Income Statement
    'ifrs_Revenue': 'ifrs-full_Revenue',
    'ifrs_CostOfSales': 'ifrs-full_CostOfSales',
    'ifrs_GrossProfit': 'ifrs-full_GrossProfit',
    'ifrs_ProfitLoss': 'ifrs-full_ProfitLoss',
    'ifrs_ProfitLossBeforeTax': 'ifrs-full_ProfitLossBeforeTax',
    'ifrs_IncomeTaxExpenseContinuingOperations': 'ifrs-full_IncomeTaxExpenseContinuingOperations',
    'ifrs_FinanceIncome': 'ifrs-full_FinanceIncome',
    'ifrs_FinanceCosts': 'ifrs-full_FinanceCosts',

    # Cash Flow
    'ifrs_CashFlowsFromUsedInOperatingActivities': 'ifrs-full_CashFlowsFromUsedInOperatingActivities',
    'ifrs_CashFlowsFromUsedInInvestingActivities': 'ifrs-full_CashFlowsFromUsedInInvestingActivities',
    'ifrs_CashFlowsFromUsedInFinancingActivities': 'ifrs-full_CashFlowsFromUsedInFinancingActivities',
}


def normalize_item_code(code: str) -> str:
    """Normalize item code to ifrs-full_ format."""
    if code in ITEM_CODE_MAPPING:
        return ITEM_CODE_MAPPING[code]
    return code


def parse_number(value) -> Optional[float]:
    """Parse Korean number format (with commas) to float."""
    if pd.isna(value) or value == '' or value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    # Remove commas and whitespace
    cleaned = str(value).replace(',', '').strip()

    if cleaned == '' or cleaned == '-':
        return None

    try:
        return float(cleaned)
    except ValueError:
        return None


def get_available_date(fiscal_date: str, fiscal_month: int) -> str:
    """
    Calculate when financial data becomes publicly available.
    Implements 45/90 rule for look-ahead bias prevention.

    Args:
        fiscal_date: Period end date (YYYY-MM-DD)
        fiscal_month: Company's fiscal year end month (결산월 / fiscal settlement month)

    Returns:
        First date the data can be used in trading (YYYYMMDD)
    """
    end = datetime.strptime(fiscal_date, "%Y-%m-%d")
    lag = 90 if end.month == fiscal_month else 45
    return (end + timedelta(days=lag + 1)).strftime("%Y%m%d")


def extract_stock_code(raw_code: str) -> str:
    """Extract stock code from [XXXXXX] format."""
    match = re.search(r'\[(\d{6})\]', str(raw_code))
    if match:
        return match.group(1)
    return str(raw_code).strip()


def extract_consolidation_type(statement_type: str) -> str:
    """Extract consolidation type (별도=standalone / 연결=consolidated) from statement type string."""
    if '연결' in str(statement_type):
        return '연결'
    elif '별도' in str(statement_type):
        return '별도'
    return '별도'  # Default


class FinancialDataLoader:
    """Imports DART archives as dated observations (financial_vintages)."""

    METRIC_CODES = {
        "ifrs-full_Equity": "equity", "ifrs-full_Assets": "assets",
        "ifrs-full_CashFlowsFromUsedInOperatingActivities": "operating_cf",
        "ifrs-full_ProfitLoss": "net_income", "ifrs-full_GrossProfit": "gross_profit",
    }

    def __init__(self, db_path: str, raw_data_dir: str):
        self.db_path = Path(db_path)
        self.raw_data_dir = Path(raw_data_dir)
        self.conn = None

    def connect(self):
        self.conn = sqlite3.connect(self.db_path, timeout=300)

    def close(self):
        if self.conn:
            self.conn.close()

    def create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS financial_vintages (
                stock_code TEXT, fiscal_date TEXT, fiscal_month INTEGER, sector TEXT,
                source_stamp TEXT, available_date TEXT, item TEXT, amount REAL,
                current_quarter REAL, prior_quarter REAL,
                PRIMARY KEY(stock_code, fiscal_date, source_stamp, item)
            )
        """)
        self.conn.execute("CREATE TABLE IF NOT EXISTS financial_archive_imports (filename TEXT PRIMARY KEY)")
        self.conn.commit()

    def read_zip_file(self, zip_path: Path) -> pd.DataFrame:
        """Read every tab-separated CP949 statement file in a DART archive."""
        dfs = []
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for file_name in zf.namelist():
                if file_name.endswith('.txt'):
                    with zf.open(file_name) as f:
                        content = f.read().decode('cp949', errors='replace')
                        dfs.append(pd.read_csv(io.StringIO(content), sep='\t', dtype=str, on_bad_lines='skip'))
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    def process_file(self, zip_path: Path) -> Tuple[int, int]:
        """Import one archive. Returns (stock periods, observations)."""
        filename = zip_path.name
        statement_type = next((t for t in ("BS", "PL", "CF") if f"_{t}_" in filename), None)
        if statement_type is None:
            logger.info(f"Skipping {filename}")
            return (0, 0)

        # The export is a knowable vintage even when the original filing timestamp is absent.
        stamp = re.search(r"_(\d{14})(?:\.zip)?$", filename, re.I)
        if not stamp:
            raise ValueError(f"Missing source snapshot timestamp in {filename}")
        source_stamp = stamp.group(1)
        snapshot_floor = (datetime.strptime(source_stamp, "%Y%m%d%H%M%S")
                          + timedelta(days=1)).strftime("%Y%m%d")
        df = self.read_zip_file(zip_path)
        if df.empty:
            logger.warning(f"Empty dataframe for {filename}")
            return (0, 0)

        found: Dict[tuple, Dict[str, list]] = {}
        for row in df.itertuples(index=False, name=None):
            if len(row) < 13:
                continue
            item = self.METRIC_CODES.get(normalize_item_code(str(row[10]).strip()))
            if not item or str(row[9]).strip() != "KRW":
                continue
            stock, fiscal, month = extract_stock_code(row[1]), str(row[7]).strip(), int(row[6])
            available = max(snapshot_floor, get_available_date(fiscal, month))
            quarterly = statement_type == "PL" and ("분기" in str(row[8]) or "반기" in str(row[8]))
            amount = parse_number(row[13] if statement_type == "PL" and len(row) > 13 else row[12])
            current = parse_number(row[12]) if quarterly else None
            prior = parse_number(row[14]) if quarterly and len(row) > 14 else None
            record = (stock, fiscal, month, str(row[5]).strip(), source_stamp, available,
                      item, amount, current, prior)
            found.setdefault((stock, fiscal), {}).setdefault(extract_consolidation_type(row[0]), []).append(record)
        # Consolidated statements when filed; standalone for firms without subsidiaries (~20% of filers).
        records = [r for kinds in found.values() for r in kinds.get("연결", kinds.get("별도", []))]
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO financial_vintages VALUES (?,?,?,?,?,?,?,?,?,?)", records
            )
            self.conn.execute("INSERT OR IGNORE INTO financial_archive_imports VALUES (?)", (filename,))
        return (len(found), len(records))

    def process_all(self, pattern: str = "*.zip") -> Dict[str, int]:
        zip_files = [f for f in sorted(self.raw_data_dir.glob(pattern)) if '_CE_' not in f.name]
        logger.info(f"Found {len(zip_files)} files to process (excluding CE)")
        stats = {'files_processed': 0, 'total_items': 0, 'errors': 0}
        for i, zip_path in enumerate(zip_files):
            try:
                _, items = self.process_file(zip_path)
                stats['files_processed'] += 1
                stats['total_items'] += items
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(zip_files)} files...")
            except Exception as e:
                logger.error(f"Error processing {zip_path.name}: {e}")
                stats['errors'] += 1
        stats['vintage_records'] = self.conn.execute("SELECT COUNT(*) FROM financial_vintages").fetchone()[0]
        return stats


def load_financial_data(db_path: str, raw_data_dir: str) -> Dict[str, int]:
    """
    Main entry point to load financial data.

    Args:
        db_path: Path to SQLite database
        raw_data_dir: Path to raw_financial/ directory

    Returns:
        Statistics dict
    """
    loader = FinancialDataLoader(db_path, raw_data_dir)
    loader.connect()

    try:
        loader.create_tables()
        stats = loader.process_all()

        logger.info("=" * 50)
        logger.info("Financial Data Loading Complete!")
        logger.info(f"  Files processed: {stats['files_processed']}")
        logger.info(f"  Vintage records: {stats['vintage_records']}")
        logger.info(f"  Errors: {stats['errors']}")
        logger.info("=" * 50)

        return stats

    finally:
        loader.close()


if __name__ == "__main__":
    import sys
    import os

    # Get project root directory for relative paths
    script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    project_root = script_dir.parent

    # Default paths (relative to project root)
    db_path = project_root / "data" / "krx_stock_data.db"
    raw_data_dir = project_root / "data" / "raw_financial"

    if len(sys.argv) > 1:
        db_path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        raw_data_dir = Path(sys.argv[2])

    load_financial_data(str(db_path), str(raw_data_dir))
