#!/usr/bin/env python3
"""
Enhanced TCI 13F Portfolio Simulation
This script gathers all TCI (The Children's Investment Fund Management) 13F filings
since inception and simulates a synthetic portfolio that copies their trades and weights.

Features:
- Uses SEC EDGAR API for 13F data
- Falls back to Yahoo Finance CSV API for price data
- Includes comprehensive CUSIP-to-ticker mapping
- Tracks performance metrics and generates reports

CIK for TCI: 0001352624
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from xml.etree import ElementTree as ET
import time
from typing import Dict, List, Tuple, Optional
from io import StringIO
import re
import json

class TCI13FSimulator:
    """Simulates a portfolio based on TCI's 13F filings"""

    def __init__(self, cik: str = "0001352624", initial_capital: float = 10_000_000):
        """
        Initialize the simulator

        Args:
            cik: TCI's CIK number
            initial_capital: Starting portfolio value in USD
        """
        self.cik = cik.zfill(10)
        self.initial_capital = initial_capital
        # SEC requires proper User-Agent with contact info
        self.headers = {
            'User-Agent': 'Portfolio Analysis Tool research@university.edu',
            'Accept-Encoding': 'gzip, deflate'
        }
        self.filings = []
        self.portfolio_history = []
        self.price_cache = {}

    def get_all_13f_filings(self) -> List[Dict]:
        """Fetch all 13F-HR filings for TCI from SEC EDGAR"""
        print(f"Fetching 13F filings for CIK: {self.cik}")

        url = f"https://data.sec.gov/submissions/CIK{self.cik}.json"

        time.sleep(0.2)
        response = requests.get(url, headers=self.headers)

        if response.status_code != 200:
            raise Exception(f"Failed to fetch filings: {response.status_code}")

        data = response.json()
        filings_data = data.get('filings', {}).get('recent', {})

        filings = []
        for i in range(len(filings_data.get('accessionNumber', []))):
            form_type = filings_data['form'][i]
            if form_type in ['13F-HR', '13F-HR/A']:
                filing = {
                    'accession_number': filings_data['accessionNumber'][i],
                    'filing_date': filings_data['filingDate'][i],
                    'report_date': filings_data['reportDate'][i],
                    'form_type': form_type,
                }
                filings.append(filing)

        filings.sort(key=lambda x: x['filing_date'])

        print(f"Found {len(filings)} 13F filings from {filings[0]['filing_date']} to {filings[-1]['filing_date']}")

        return filings

    def parse_13f_filing(self, accession_number: str) -> pd.DataFrame:
        """Parse a specific 13F filing to extract holdings"""
        acc_no_clean = accession_number.replace('-', '')
        base_url = f"https://www.sec.gov/Archives/edgar/data/{int(self.cik)}/{acc_no_clean}"

        xml_patterns = [
            'infotable.xml',
            'form13fInfoTable.xml',
            'primary_doc.xml',
            f'{accession_number}.xml',
            f'{accession_number}-infotable.xml'
        ]

        holdings_df = None

        # Get index to find XML file
        time.sleep(0.2)
        index_url = f"{base_url}/{accession_number}-index.htm"

        try:
            response = requests.get(index_url, headers=self.headers)
            if response.status_code == 200:
                xml_files = re.findall(r'<a href="([^"]*\.xml)"', response.text, re.IGNORECASE)
                if xml_files:
                    xml_patterns = xml_files + xml_patterns
        except:
            pass

        # Try each pattern
        for pattern in xml_patterns:
            try:
                url = f"{base_url}/{pattern}"
                time.sleep(0.2)
                response = requests.get(url, headers=self.headers)

                if response.status_code == 200:
                    holdings_df = self._parse_xml_holdings(response.content)
                    if holdings_df is not None and len(holdings_df) > 0:
                        break
            except:
                continue

        if holdings_df is None or len(holdings_df) == 0:
            print(f"  Warning: Could not parse holdings for {accession_number}")
            return pd.DataFrame()

        return holdings_df

    def _parse_xml_holdings(self, xml_content: bytes) -> pd.DataFrame:
        """Parse XML content to extract holdings information"""
        try:
            root = ET.fromstring(xml_content)

            holdings = []
            info_tables = root.findall('.//infoTable') or root.findall('.//{*}infoTable')

            for entry in info_tables:
                try:
                    holding = {}

                    name_elem = entry.find('.//{*}nameOfIssuer') or entry.find('.//nameOfIssuer')
                    holding['issuer_name'] = name_elem.text if name_elem is not None else ''

                    cusip_elem = entry.find('.//{*}cusip') or entry.find('.//cusip')
                    holding['cusip'] = cusip_elem.text if cusip_elem is not None else ''

                    value_elem = entry.find('.//{*}value') or entry.find('.//value')
                    holding['value'] = float(value_elem.text) * 1000 if value_elem is not None else 0

                    shares_elem = entry.find('.//{*}sshPrnamt') or entry.find('.//sshPrnamt')
                    holding['shares'] = float(shares_elem.text) if shares_elem is not None else 0

                    sh_type_elem = entry.find('.//{*}sshPrnamtType') or entry.find('.//sshPrnamtType')
                    holding['share_type'] = sh_type_elem.text if sh_type_elem is not None else 'SH'

                    holdings.append(holding)
                except:
                    continue

            if not holdings:
                return pd.DataFrame()

            df = pd.DataFrame(holdings)
            total_value = df['value'].sum()
            df['weight'] = df['value'] / total_value if total_value > 0 else 0

            return df

        except Exception as e:
            return pd.DataFrame()

    def get_ticker_from_cusip(self, cusip: str, issuer_name: str) -> Optional[str]:
        """Map CUSIP to ticker symbol using issuer name"""
        name = issuer_name.upper().strip()

        # Comprehensive mapping of common holdings
        mappings = {
            'ALPHABET': 'GOOGL', 'GOOGLE': 'GOOGL',
            'META PLATFORMS': 'META', 'FACEBOOK': 'META',
            'MICROSOFT': 'MSFT', 'APPLE': 'AAPL', 'AMAZON': 'AMZN',
            'TESLA': 'TSLA', 'NVIDIA': 'NVDA', 'NVDA': 'NVDA',
            'BERKSHIRE HATHAWAY': 'BRK.B', 'JPMORGAN': 'JPM',
            'VISA': 'V', 'MASTERCARD': 'MA', 'NETFLIX': 'NFLX',
            'ADOBE': 'ADBE', 'SALESFORCE': 'CRM', 'ORACLE': 'ORCL',
            'INTEL': 'INTC', 'CISCO': 'CSCO', 'PAYPAL': 'PYPL',
            'WALT DISNEY': 'DIS', 'DISNEY': 'DIS', 'NIKE': 'NKE',
            'MCDONALD': 'MCD', 'COCA-COLA': 'KO', 'PEPSI': 'PEP',
            'PROCTER & GAMBLE': 'PG', 'HOME DEPOT': 'HD',
            'WALMART': 'WMT', 'TARGET': 'TGT', 'COSTCO': 'COST',
            'STARBUCKS': 'SBUX', 'BOOKING': 'BKNG', 'AIRBNB': 'ABNB',
            'UBER': 'UBER', 'LYFT': 'LYFT', 'TWITTER': 'TWTR',
            'SNAP': 'SNAP', 'PINTEREST': 'PINS', 'SPOTIFY': 'SPOT',
            'ROKU': 'ROKU', 'ZOOM': 'ZM', 'DOCUSIGN': 'DOCU',
            'SNOWFLAKE': 'SNOW', 'PALANTIR': 'PLTR', 'ROBLOX': 'RBLX',
            'UNITY': 'U', 'QUALCOMM': 'QCOM', 'BROADCOM': 'AVGO',
            'TEXAS INSTRUMENTS': 'TXN', 'AMD': 'AMD', 'ADVANCED MICRO': 'AMD',
            'BOEING': 'BA', 'LOCKHEED': 'LMT', 'RAYTHEON': 'RTX',
            'CATERPILLAR': 'CAT', 'DEERE': 'DE', 'FORD': 'F',
            'GENERAL MOTORS': 'GM', 'EXXON': 'XOM', 'CHEVRON': 'CVX',
            'CONOCOPHILLIPS': 'COP', 'SCHLUMBERGER': 'SLB',
            'HALLIBURTON': 'HAL', 'MARATHON': 'MRO',
            'BANK OF AMERICA': 'BAC', 'WELLS FARGO': 'WFC',
            'CITIGROUP': 'C', 'GOLDMAN SACHS': 'GS',
            'MORGAN STANLEY': 'MS', 'AMERICAN EXPRESS': 'AXP',
            'PFIZER': 'PFE', 'JOHNSON & JOHNSON': 'JNJ',
            'MERCK': 'MRK', 'ELI LILLY': 'LLY', 'ABBVIE': 'ABBV',
            'BRISTOL-MYERS': 'BMY', 'AMGEN': 'AMGN', 'GILEAD': 'GILD',
            'MODERNA': 'MRNA', 'REGENERON': 'REGN', 'VERTEX': 'VRTX',
            'BIOGEN': 'BIIB', 'ILLUMINA': 'ILMN',
            'UNITEDHEALTH': 'UNH', 'CVS': 'CVS', 'CIGNA': 'CI',
            'ANTHEM': 'ANTM', 'HUMANA': 'HUM',
            'AT&T': 'T', 'VERIZON': 'VZ', 'T-MOBILE': 'TMUS',
            'COMCAST': 'CMCSA', 'CHARTER': 'CHTR',
            'DELTA': 'DAL', 'UNITED AIRLINES': 'UAL', 'AMERICAN AIRLINES': 'AAL',
            'SOUTHWEST': 'LUV', 'CARNIVAL': 'CCL', 'ROYAL CARIBBEAN': 'RCL',
            'MARRIOTT': 'MAR', 'HILTON': 'HLT',
            'TESLA INC': 'TSLA', 'FORD MOTOR': 'F',
            'S&P GLOBAL': 'SPGI', 'MOODY': 'MCO',
            'BLACKROCK': 'BLK', 'CHARLES SCHWAB': 'SCHW',
            'BLOCK INC': 'SQ', 'SQUARE': 'SQ',
            'SHOPIFY': 'SHOP', 'ETSY': 'ETSY', 'EBAY': 'EBAY',
            'SONY': 'SONY', 'NINTENDO': 'NTDOY',
            'ALIBABA': 'BABA', 'TENCENT': 'TCEHY', 'BAIDU': 'BIDU',
            'JD.COM': 'JD', 'PINDUODUO': 'PDD',
            'TAIWAN SEMICONDUCTOR': 'TSM', 'ASML': 'ASML',
            'SAMSUNG': '005930.KS', 'SAP': 'SAP',
            'MONGODB': 'MDB', 'SERVICENOW': 'NOW',
            'WORKDAY': 'WDAY', 'SPLUNK': 'SPLK',
            'CROWDSTRIKE': 'CRWD', 'OKTA': 'OKTA',
            'DATADOG': 'DDOG', 'ELASTIC': 'ESTC',
            'CLOUDFLARE': 'NET', 'TWILIO': 'TWLO',
            'SQUARE INC': 'SQ', 'AFFIRM': 'AFRM',
            'COINBASE': 'COIN', 'ROBINHOOD': 'HOOD',
        }

        for key, ticker in mappings.items():
            if key in name:
                return ticker

        # Try extracting ticker-like string
        first_word = name.split()[0] if name else ''
        if len(first_word) <= 5 and first_word.isalpha():
            return first_word

        return None

    def get_historical_prices(self, ticker: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Get historical price data using Yahoo Finance CSV API

        Args:
            ticker: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with historical prices or None
        """
        cache_key = f"{ticker}_{start_date}_{end_date}"
        if cache_key in self.price_cache:
            return self.price_cache[cache_key]

        try:
            # Convert dates to Unix timestamps
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')

            start_ts = int(start_dt.timestamp())
            end_ts = int(end_dt.timestamp())

            # Yahoo Finance CSV download URL
            url = f"https://query1.finance.yahoo.com/v7/finance/download/{ticker}"
            params = {
                'period1': start_ts,
                'period2': end_ts,
                'interval': '1d',
                'events': 'history'
            }

            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            time.sleep(0.1)  # Rate limiting
            response = requests.get(url, params=params, headers=headers)

            if response.status_code == 200:
                df = pd.read_csv(StringIO(response.text))
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.set_index('Date')

                self.price_cache[cache_key] = df
                return df
            else:
                return None

        except Exception as e:
            print(f"  Error fetching prices for {ticker}: {e}")
            return None

    def simulate_portfolio(self):
        """Run the full portfolio simulation"""
        print("\n" + "="*80)
        print("TCI 13F PORTFOLIO SIMULATION")
        print("="*80)

        # Get all filings
        self.filings = self.get_all_13f_filings()

        if not self.filings:
            print("No filings found!")
            return

        print(f"\nSimulating portfolio with initial capital: ${self.initial_capital:,.0f}")
        print(f"Strategy: Rebalance to match TCI holdings when each 13F is filed")
        print(f"Note: 13Fs are filed ~45 days after quarter end\n")

        # Portfolio tracking
        cash = self.initial_capital
        holdings = {}
        portfolio_values = []

        # Process each filing
        for i, filing in enumerate(self.filings):
            print(f"\n[{i+1}/{len(self.filings)}] Processing filing: {filing['filing_date']} (Report Date: {filing['report_date']})")

            # Parse the filing
            holdings_df = self.parse_13f_filing(filing['accession_number'])

            if len(holdings_df) == 0:
                print("  No holdings data available, skipping...")
                continue

            print(f"  Found {len(holdings_df)} positions, Total Value: ${holdings_df['value'].sum():,.0f}")

            # Map CUSIPs to tickers
            holdings_df['ticker'] = holdings_df.apply(
                lambda row: self.get_ticker_from_cusip(row['cusip'], row['issuer_name']),
                axis=1
            )

            holdings_df = holdings_df[holdings_df['ticker'].notna()].copy()
            print(f"  Mapped {len(holdings_df)} positions to tickers")

            if len(holdings_df) == 0:
                continue

            # Show top 10 holdings
            top_holdings = holdings_df.nlargest(10, 'weight')[['issuer_name', 'ticker', 'weight', 'value']]
            print("\n  Top 10 Holdings:")
            for _, row in top_holdings.iterrows():
                print(f"    {row['ticker']:6s} {row['issuer_name'][:40]:40s} {row['weight']*100:5.2f}%")

            # Get filing date
            filing_date = datetime.strptime(filing['filing_date'], '%Y-%m-%d')

            # Calculate current portfolio value
            current_portfolio_value = cash

            for ticker, shares in holdings.items():
                try:
                    hist = self.get_historical_prices(
                        ticker,
                        filing['filing_date'],
                        (filing_date + timedelta(days=5)).strftime('%Y-%m-%d')
                    )

                    if hist is not None and len(hist) > 0:
                        price = hist['Close'].iloc[0]
                        current_portfolio_value += shares * price
                except:
                    pass

            print(f"\n  Current Portfolio Value: ${current_portfolio_value:,.0f}")

            # Liquidate all positions
            cash = current_portfolio_value
            holdings = {}

            # Rebalance to match TCI's weights
            successful = 0
            failed = 0

            for _, row in holdings_df.iterrows():
                ticker = row['ticker']
                target_weight = row['weight']
                target_value = current_portfolio_value * target_weight

                try:
                    hist = self.get_historical_prices(
                        ticker,
                        filing['filing_date'],
                        (filing_date + timedelta(days=5)).strftime('%Y-%m-%d')
                    )

                    if hist is not None and len(hist) > 0:
                        price = hist['Close'].iloc[0]
                        shares = target_value / price
                        holdings[ticker] = shares
                        cash -= target_value
                        successful += 1
                    else:
                        failed += 1
                except:
                    failed += 1

            print(f"  Rebalanced: {successful} successful, {failed} failed")

            # Record portfolio value
            portfolio_values.append({
                'date': filing['filing_date'],
                'report_date': filing['report_date'],
                'portfolio_value': current_portfolio_value,
                'cash': cash,
                'num_positions': len(holdings),
                'return_pct': (current_portfolio_value / self.initial_capital - 1) * 100
            })

        # Convert to DataFrame
        self.portfolio_history = pd.DataFrame(portfolio_values)

        # Print final results
        if len(self.portfolio_history) > 0:
            final_value = self.portfolio_history['portfolio_value'].iloc[-1]
            total_return = (final_value / self.initial_capital - 1) * 100

            print("\n" + "="*80)
            print("SIMULATION RESULTS")
            print("="*80)
            print(f"Initial Capital:    ${self.initial_capital:,.0f}")
            print(f"Final Value:        ${final_value:,.0f}")
            print(f"Total Return:       {total_return:.2f}%")
            print(f"Number of Periods:  {len(self.portfolio_history)}")

            if len(self.portfolio_history) > 1:
                start_date = datetime.strptime(self.portfolio_history['date'].iloc[0], '%Y-%m-%d')
                end_date = datetime.strptime(self.portfolio_history['date'].iloc[-1], '%Y-%m-%d')
                years = (end_date - start_date).days / 365.25

                if years > 0:
                    cagr = (pow(final_value / self.initial_capital, 1/years) - 1) * 100
                    print(f"Time Period:        {years:.2f} years")
                    print(f"CAGR:               {cagr:.2f}%")

        return self.portfolio_history

    def save_results(self, filename: str = "tci_portfolio_results.csv"):
        """Save results to CSV"""
        if len(self.portfolio_history) > 0:
            self.portfolio_history.to_csv(filename, index=False)
            print(f"\nResults saved to: {filename}")

    def create_summary_report(self):
        """Create a text summary report"""
        if len(self.portfolio_history) == 0:
            return

        report = []
        report.append("="*80)
        report.append("TCI 13F PORTFOLIO SIMULATION - DETAILED REPORT")
        report.append("="*80)
        report.append("")

        final_value = self.portfolio_history['portfolio_value'].iloc[-1]
        total_return = (final_value / self.initial_capital - 1) * 100

        report.append(f"Initial Capital:     ${self.initial_capital:,.0f}")
        report.append(f"Final Portfolio Value: ${final_value:,.0f}")
        report.append(f"Total Return:        {total_return:.2f}%")
        report.append("")

        if len(self.portfolio_history) > 1:
            start_date = datetime.strptime(self.portfolio_history['date'].iloc[0], '%Y-%m-%d')
            end_date = datetime.strptime(self.portfolio_history['date'].iloc[-1], '%Y-%m-%d')
            years = (end_date - start_date).days / 365.25

            if years > 0:
                cagr = (pow(final_value / self.initial_capital, 1/years) - 1) * 100
                report.append(f"Time Period:         {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
                report.append(f"Duration:            {years:.2f} years")
                report.append(f"CAGR:                {cagr:.2f}%")
                report.append("")

        report.append("Quarterly Performance:")
        report.append("-" * 80)
        report.append(f"{'Date':<12} {'Report Date':<12} {'Portfolio Value':<20} {'Return %':<12} {'Positions':<10}")
        report.append("-" * 80)

        for _, row in self.portfolio_history.iterrows():
            report.append(f"{row['date']:<12} {row['report_date']:<12} ${row['portfolio_value']:>18,.0f} {row['return_pct']:>10.2f}% {row['num_positions']:>8}")

        report.append("="*80)

        report_text = "\n".join(report)
        print("\n" + report_text)

        with open("tci_portfolio_report.txt", "w") as f:
            f.write(report_text)
        print("\nReport saved to: tci_portfolio_report.txt")


def main():
    """Main execution function"""
    print("Starting TCI 13F Portfolio Simulation...")
    print("This may take several minutes due to API rate limiting.\n")

    simulator = TCI13FSimulator(
        cik="0001352624",
        initial_capital=10_000_000
    )

    try:
        results = simulator.simulate_portfolio()

        if results is not None and len(results) > 0:
            simulator.save_results("tci_portfolio_results.csv")
            simulator.create_summary_report()
        else:
            print("\nNo results generated. Please check for errors above.")

    except Exception as e:
        print(f"\nError during simulation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
