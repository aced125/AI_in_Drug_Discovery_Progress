# TCI 13F Portfolio Replication Strategy

A comprehensive Python-based simulation that replicates The Children's Investment Fund Management (TCI) portfolio based on their quarterly 13F filings.

## Project Overview

This project demonstrates a systematic approach to tracking and replicating institutional investor positions using publicly available 13F filings. The simulation copies TCI's trades and weights as soon as each quarterly 13F filing is published by the SEC.

**TCI Fund Details:**
- **Name**: The Children's Investment Fund Management
- **Founded**: 2003
- **Founder**: Christopher Hohn
- **Strategy**: Activist value investing with concentrated positions
- **CIK Number**: 0001352624

## What This Project Does

1. **Data Collection**: Fetches all TCI 13F-HR filings from SEC EDGAR since inception
2. **Portfolio Parsing**: Extracts holdings, positions, and weights from each filing
3. **Price Data**: Downloads historical stock prices for all holdings
4. **Portfolio Simulation**:
   - Rebalances portfolio when each 13F is filed (~45 days after quarter end)
   - Matches TCI's disclosed weights
   - Tracks performance over time
5. **Analysis**: Calculates returns, CAGR, volatility, and other metrics

## Files in This Project

```
├── tci_simulation_demo.py              # DEMO: Works with sample data (run this first!)
├── enhanced_tci_simulation.py          # Full simulation with real SEC data
├── tci_13f_portfolio_simulation.py     # Original version with yfinance
├── requirements.txt                     # Python dependencies
├── README_TCI_SIMULATION.md            # Detailed methodology documentation
├── demo_tci_results.csv                # Sample output: quarterly performance
└── demo_tci_report.txt                 # Sample output: detailed report
```

## Quick Start

### 1. Run the Demo (Recommended First Step)

The demo uses simulated but realistic data to show how the strategy works:

```bash
# Install dependencies
pip install pandas numpy requests

# Run demo
python3 tci_simulation_demo.py
```

**Demo Output:**
```
Initial Capital:     $10,000,000
Final Value:         $17,072,221
Total Return:        70.72%
Time Period:         4.50 years
CAGR:                12.62%
```

### 2. Run with Real TCI Data

```bash
# Requires SEC EDGAR API access
python3 enhanced_tci_simulation.py
```

**Note**: SEC may block requests. See "SEC API Access" section below.

## How the Strategy Works

### The 13F Filing System

- **What is a 13F**: Quarterly report filed by institutional investors managing $100M+
- **What it contains**: All long U.S. equity positions over $200,000
- **Filing deadline**: 45 days after quarter end
- **What it misses**: Shorts, derivatives, non-U.S. stocks, small positions

### Replication Strategy

```
Quarter End (e.g., March 31)
    ↓
45 days pass...
    ↓
13F Filed (e.g., May 15)  ← WE REBALANCE HERE
    ↓
Parse holdings & weights
    ↓
Get prices on filing date
    ↓
Liquidate old positions
    ↓
Buy new positions to match TCI's weights
    ↓
Hold until next 13F
```

### Key Insight: The 45-Day Lag

This is a **lagging strategy**. By the time we see TCI's positions:
- They were built 45-90 days ago
- Market conditions may have changed
- TCI may have already adjusted their positions
- We're always trading on stale information

**Expected Impact:**
- Lower returns than TCI's actual fund
- Higher tracking error
- Still useful for studying TCI's investment style

## Sample Results (Demo Data)

### Performance Summary
- **Initial Capital**: $10,000,000
- **Final Value**: $17,072,221
- **Total Return**: +70.72%
- **CAGR**: 12.62%
- **Period**: May 2020 - Nov 2024 (4.5 years)
- **Number of Rebalances**: 19 quarters

### Portfolio Evolution

**Early 2020** (Pre-AI boom):
- Top holding: GOOGL (16%)
- Diversified across FAANG stocks
- Traditional tech concentration

**2023-2024** (AI era):
- Top holding: NVDA (27%)
- Massive shift to AI/semiconductor exposure
- META increased significantly

### Risk Metrics
- **Avg Quarterly Return**: 3.93%
- **Return Volatility**: 3.47%
- **Sharpe Ratio**: ~1.13

## Technical Implementation

### 1. SEC EDGAR API

```python
# Fetch filings
url = f"https://data.sec.gov/submissions/CIK{cik}.json"
```

**Returns**: List of all 13F-HR filings with accession numbers and dates

### 2. XML Parsing

Each 13F contains an XML information table:

```xml
<infoTable>
    <nameOfIssuer>NVIDIA CORP</nameOfIssuer>
    <cusip>67066G104</cusip>
    <value>2500000</value>  <!-- in thousands -->
    <sshPrnamt>25000</sshPrnamt>  <!-- shares -->
</infoTable>
```

### 3. CUSIP to Ticker Mapping

Major challenge: 13Fs use CUSIPs, not ticker symbols.

**Solutions**:
1. Manual mapping of common stocks (included in code)
2. Third-party CUSIP lookup services
3. Fuzzy matching on company names

### 4. Historical Price Data

Uses Yahoo Finance API to get closing prices on filing dates:

```python
url = f"https://query1.finance.yahoo.com/v7/finance/download/{ticker}"
```

## Key Assumptions & Limitations

### Assumptions
1. **Perfect Execution**: Can buy at closing prices
2. **No Transaction Costs**: Zero fees and commissions
3. **Perfect Liquidity**: All orders filled immediately
4. **No Slippage**: Get exact prices
5. **No Taxes**: Pre-tax returns

### Limitations

1. **45-Day Information Lag**
   - See positions 1.5-3 months after they were built
   - Can't capture intra-quarter trading
   - Miss TCI's timing advantage

2. **Incomplete Picture**
   - Only long U.S. equities
   - No shorts, options, derivatives
   - No international positions
   - Positions under $200k threshold not reported

3. **Ticker Mapping Issues**
   - Not all CUSIPs can be mapped to tickers
   - Delisted stocks cause problems
   - Corporate actions (mergers, splits) complicate things

4. **Survivorship Bias**
   - Can only backtest with stocks that have available price data
   - Delisted companies may be excluded

## SEC API Access Issues

The SEC EDGAR API may return 403 errors due to:

1. **User-Agent Requirements**: Must include proper contact info
2. **Rate Limiting**: Max 10 requests per second
3. **IP Restrictions**: Some IPs may be blocked

### Workarounds

**Option 1: Fix User-Agent**
```python
headers = {
    'User-Agent': 'YourName your.email@example.com'
}
```

**Option 2: Manual Download**
1. Visit: https://www.sec.gov/cgi-bin/browse-edgar?CIK=0001352624&type=13F
2. Download XML files manually
3. Modify script to read local files

**Option 3: Use Third-Party Services**
- SEC-API.io
- Alpha Vantage
- QuiverQuant

## Understanding the Results

### What Good Performance Means

A **12-13% CAGR** from this strategy would be impressive because:
- Trading on 45-day old information
- No insider knowledge
- Purely mechanical replication
- Demonstrates power of following smart institutional money

### Comparison Benchmarks

- **S&P 500**: ~10% long-term CAGR
- **TCI Actual Returns**: Historically 20%+ annually
- **This Strategy**: Likely 8-15% due to lag

### Why Returns Trail TCI

1. **Timing**: We buy after the move is public
2. **Activism Premium**: TCI creates value through activism (we can't)
3. **Full Portfolio**: We miss their shorts, options, international positions
4. **Selection Bias**: They see their full portfolio, we see what's reported

## Extending This Project

### Ideas for Enhancement

1. **Add Benchmark Comparison**
   - Compare to S&P 500
   - Calculate alpha and beta
   - Tracking error analysis

2. **Transaction Cost Model**
   - Add realistic commissions
   - Model market impact
   - Include bid-ask spreads

3. **Multiple Managers**
   - Track multiple 13F filers
   - Create ensemble portfolio
   - Study correlation between managers

4. **Machine Learning**
   - Predict which positions will be increased
   - Identify patterns in holdings changes
   - Forecast position sizing

5. **Real-Time Updates**
   - Auto-fetch new 13Fs when filed
   - Send alerts for major changes
   - Track position changes quarter-over-quarter

## Code Architecture

### Class Structure

```python
class TCI13FSimulator:
    def __init__(self, cik, initial_capital)
    def get_all_13f_filings()           # Fetch from SEC
    def parse_13f_filing(accession_no)   # Extract holdings
    def get_ticker_from_cusip(cusip)     # Map to symbols
    def get_historical_prices(ticker)    # Download prices
    def simulate_portfolio()             # Run simulation
    def save_results()                   # Export CSV
    def create_summary_report()          # Generate report
```

### Data Flow

```
SEC EDGAR API
    ↓
13F Filings (JSON)
    ↓
XML Info Tables
    ↓
Holdings DataFrame (CUSIP, Value, Shares)
    ↓
Ticker Mapping
    ↓
Yahoo Finance API
    ↓
Historical Prices
    ↓
Portfolio Rebalancing
    ↓
Performance Tracking
    ↓
Results (CSV, Charts, Reports)
```

## Requirements

### Python Packages
```
pandas>=1.5.0
numpy>=1.23.0
requests>=2.28.0
matplotlib>=3.6.0     # Optional: for charts
```

### System Requirements
- Python 3.7+
- Internet connection (for API calls)
- ~100MB disk space for cache

## Use Cases

### Academic Research
- Study institutional investor behavior
- Analyze portfolio concentration
- Examine sector rotation patterns
- Test market efficiency theories

### Investment Analysis
- Understand TCI's investment style
- Identify their conviction picks
- Track changes in strategy over time
- Learn from successful activists

### Educational
- Learn about 13F filings
- Understand portfolio construction
- Practice data science skills
- Study financial APIs

## Disclaimers

⚠️ **Important Notices**:

1. **Not Investment Advice**: This is for educational purposes only
2. **Past Performance**: Does not guarantee future results
3. **Lagging Strategy**: The 45-day delay significantly impacts viability
4. **Risk Warning**: Stock investing carries substantial risk
5. **No Affiliation**: Not affiliated with or endorsed by TCI Fund Management

## About TCI Fund Management

Founded by Christopher Hohn in 2003, TCI is known for:

- **Activist Investing**: Pushes for corporate change
- **Concentrated Positions**: 10-20 large holdings
- **Long-Term Focus**: Multi-year holding periods
- **Charitable Giving**: Donates significant profits
- **Strong Track Record**: Historically high returns

**Notable Campaigns**:
- CSX Railroad (2008)
- European Aeronautic Defence and Space (2006)
- Deutsche Börse (2005)

## Contributing

Ideas for contributions:
- Improve CUSIP-to-ticker mapping
- Add more institutional managers
- Create interactive visualizations
- Build web dashboard
- Add real-time monitoring

## License

This project is for educational purposes. Data from SEC EDGAR is public domain.

## Resources

- **SEC EDGAR**: https://www.sec.gov/edgar
- **13F Filing Search**: https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001352624&type=13F
- **TCI Website**: https://www.tcifund.com
- **Form 13F Guide**: https://www.sec.gov/files/form13f.pdf

## Contact & Questions

For questions about this project, please refer to:
- `README_TCI_SIMULATION.md` - Detailed methodology
- Source code comments - Implementation details
- Demo output - Expected results

---

**Created**: October 2024
**Last Updated**: October 26, 2024
**Version**: 1.0

*"The best investment you can make is in yourself and in learning from the best investors."*
