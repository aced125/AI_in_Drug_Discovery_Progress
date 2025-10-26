# TCI 13F Portfolio Simulation

This project simulates a synthetic portfolio that replicates The Children's Investment Fund Management (TCI) trades based on their quarterly 13F filings.

## Overview

The simulation:
1. Gathers all TCI 13F-HR filings since inception from SEC EDGAR
2. Extracts holdings and portfolio weights from each filing
3. Simulates buying the same positions with same weights when each 13F is filed
4. Accounts for the ~45 day reporting lag (13Fs filed 45 days after quarter end)
5. Tracks performance over time and calculates returns

## Files

- `enhanced_tci_simulation.py` - Main simulation script
- `tci_data_downloader.py` - Helper script to download 13F data
- `requirements.txt` - Python dependencies

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run Full Simulation

```bash
python3 enhanced_tci_simulation.py
```

This will:
- Fetch all TCI 13F filings from SEC EDGAR
- Parse holdings data
- Download historical prices
- Simulate the portfolio
- Generate performance reports

**Note**: The SEC EDGAR API may require proper authentication. If you encounter 403 errors, you may need to:
- Use a VPN or different IP address
- Update the User-Agent header with your actual email
- Run during off-peak hours

### Option 2: Use Pre-downloaded Data

Due to SEC API restrictions, you can manually download 13F data:

1. Visit https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001352624&type=13F&dateb=&owner=exclude&count=100
2. Download the XML info tables manually
3. Place them in `data/` directory
4. Run the simulation with local files

## How It Works

### 1. Data Collection

The script fetches TCI's 13F-HR filings using their CIK: 0001352624

Each 13F contains:
- List of equity holdings
- Number of shares
- Market value
- Filing date (typically 45 days after quarter end)

### 2. Portfolio Construction

For each quarterly filing:
- Parse all holdings and calculate portfolio weights
- Map CUSIPs to ticker symbols
- Fetch historical prices as of the filing date
- Liquidate previous positions
- Rebalance to match TCI's weights

### 3. Performance Tracking

The simulation tracks:
- Portfolio value over time
- Quarterly returns
- Cumulative returns
- Number of positions
- CAGR (Compound Annual Growth Rate)

## Key Assumptions

1. **Execution Price**: Uses closing prices on filing date
2. **Transaction Costs**: Not included (assumes zero friction)
3. **Liquidity**: Assumes all positions can be filled at market prices
4. **Reporting Lag**: Rebalances happen when 13F is filed, not when positions were originally taken
5. **Dividends**: Not included in this version
6. **Short Positions**: Not included (13F only shows long equity positions)

## Limitations

1. **45-Day Lag**: Since 13Fs are filed ~45 days after quarter end, the strategy always trades on stale information
2. **Incomplete Picture**: 13Fs only show long U.S. equity positions above $200k
3. **No Intra-Quarter Trading**: Only rebalances quarterly when new 13F is filed
4. **Mapping Issues**: CUSIP-to-ticker mapping is not perfect; some positions may be missed
5. **Historical Data**: Price data may not be available for delisted stocks

## Expected Performance

This is a **lagging strategy** that trades on 45-day old information. Expected characteristics:

- **Lower returns** than TCI's actual fund (due to information lag)
- **Higher tracking error** during volatile periods
- **Similar sector exposures** to TCI's disclosed positions
- **Quarterly turnover** based on TCI's portfolio changes

## Output Files

- `tci_portfolio_results.csv` - Quarterly portfolio values and returns
- `tci_portfolio_report.txt` - Detailed performance report
- `tci_portfolio_performance.png` - Performance charts (if matplotlib available)

## TCI Background

The Children's Investment Fund Management (TCI) is a London-based activist hedge fund founded by Christopher Hohn in 2003. The fund is known for:

- Large concentrated positions
- Activist investing approach
- Focus on long-term value creation
- High returns (historically 20%+ annualized)
- Significant charitable donations

## Disclaimer

This is for educational purposes only. Past performance does not guarantee future results. This simulation does not account for all factors affecting actual investment returns.

## Author Notes

The simulation demonstrates how institutional investor disclosures can be used to study investment strategies, but the 45-day filing lag significantly impacts the viability of simply copying 13F positions.

For actual investment decisions, consider:
- Real-time position building rather than waiting for 13Fs
- Fundamental analysis to understand why positions were taken
- Risk management and position sizing
- Transaction costs and tax implications
