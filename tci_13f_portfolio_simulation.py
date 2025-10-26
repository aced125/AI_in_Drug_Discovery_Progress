#!/usr/bin/env python3
"""
TCI 13F Portfolio Simulation
This script gathers all TCI (The Children's Investment Fund Management) 13F filings
since inception and simulates a synthetic portfolio that copies their trades and weights
as soon as each 13F is filed.

CIK for TCI: 0001352624
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from xml.etree import ElementTree as ET
import time
from typing import Dict, List, Tuple
import yfinance as yf
from io import StringIO
import re

class TCI13FSimulator:
    """Simulates a portfolio based on TCI's 13F filings"""

    def __init__(self, cik: str = "0001352624", initial_capital: float = 10_000_000):
        """
        Initialize the simulator

        Args:
            cik: TCI's CIK number
            initial_capital: Starting portfolio value in USD
        """
        self.cik = cik.zfill(10)  # SEC requires 10-digit CIK
        self.initial_capital = initial_capital
        self.headers = {
            'User-Agent': 'Portfolio Research Tool contact@example.com',
            'Accept-Encoding': 'gzip, deflate',
            'Host': 'www.sec.gov'
        }
        self.filings = []
        self.portfolio_history = []

    def get_all_13f_filings(self) -> List[Dict]:
        """
        Fetch all 13F-HR filings for TCI from SEC EDGAR

        Returns:
            List of filing metadata dictionaries
        """
        print(f"Fetching 13F filings for CIK: {self.cik}")

        # Get company filings from SEC
        url = f"https://data.sec.gov/submissions/CIK{self.cik}.json"

        time.sleep(0.2)  # Rate limiting - SEC allows 10 requests per second
        response = requests.get(url, headers=self.headers)

        if response.status_code != 200:
            raise Exception(f"Failed to fetch filings: {response.status_code}")

        data = response.json()

        # Extract 13F-HR filings
        filings_data = data.get('filings', {}).get('recent', {})

        filings = []
        for i in range(len(filings_data.get('accessionNumber', []))):
            form_type = filings_data['form'][i]
            if form_type in ['13F-HR', '13F-HR/A']:  # Include amendments
                filing = {
                    'accession_number': filings_data['accessionNumber'][i],
                    'filing_date': filings_data['filingDate'][i],
                    'report_date': filings_data['reportDate'][i],
                    'form_type': form_type,
                    'primary_document': filings_data['primaryDocument'][i]
                }
                filings.append(filing)

        # Sort by filing date
        filings.sort(key=lambda x: x['filing_date'])

        print(f"Found {len(filings)} 13F filings from {filings[0]['filing_date']} to {filings[-1]['filing_date']}")

        return filings

    def parse_13f_filing(self, accession_number: str) -> pd.DataFrame:
        """
        Parse a specific 13F filing to extract holdings

        Args:
            accession_number: SEC accession number

        Returns:
            DataFrame with holdings data
        """
        # Remove hyphens from accession number for URL
        acc_no_clean = accession_number.replace('-', '')

        # Construct URL to information table XML
        base_url = f"https://www.sec.gov/Archives/edgar/data/{int(self.cik)}/{acc_no_clean}"

        # Try to find the XML file with holdings information
        # Common patterns: infotable.xml, form13fInfoTable.xml, primary_doc.xml
        xml_patterns = [
            'infotable.xml',
            'form13fInfoTable.xml',
            'primary_doc.xml',
            f'{accession_number}.xml',
            f'{accession_number}-infotable.xml'
        ]

        holdings_df = None

        # First, get the index page to find the actual XML file
        time.sleep(0.2)  # Rate limiting
        index_url = f"{base_url}/{accession_number}-index.htm"

        try:
            response = requests.get(index_url, headers=self.headers)
            if response.status_code == 200:
                # Look for XML file in the index
                xml_files = re.findall(r'<a href="([^"]*\.xml)"', response.text, re.IGNORECASE)
                if xml_files:
                    xml_patterns = xml_files + xml_patterns
        except:
            pass

        # Try each pattern
        for pattern in xml_patterns:
            try:
                url = f"{base_url}/{pattern}"
                time.sleep(0.2)  # Rate limiting
                response = requests.get(url, headers=self.headers)

                if response.status_code == 200:
                    holdings_df = self._parse_xml_holdings(response.content)
                    if holdings_df is not None and len(holdings_df) > 0:
                        break
            except Exception as e:
                continue

        if holdings_df is None or len(holdings_df) == 0:
            print(f"  Warning: Could not parse holdings for {accession_number}")
            return pd.DataFrame()

        return holdings_df

    def _parse_xml_holdings(self, xml_content: bytes) -> pd.DataFrame:
        """
        Parse XML content to extract holdings information

        Args:
            xml_content: Raw XML bytes

        Returns:
            DataFrame with holdings
        """
        try:
            root = ET.fromstring(xml_content)

            # Find all infoTable entries
            # Handle different namespace scenarios
            namespaces = {
                'ns': 'http://www.sec.gov/edgar/document/thirteenf/informationtable',
                '': ''
            }

            holdings = []

            # Try with namespace
            info_tables = root.findall('.//ns:infoTable', namespaces)
            if not info_tables:
                # Try without namespace
                info_tables = root.findall('.//infoTable')
            if not info_tables:
                # Try other common patterns
                info_tables = root.findall('.//{http://www.sec.gov/edgar/document/thirteenf/informationtable}infoTable')

            for entry in info_tables:
                try:
                    holding = {}

                    # Extract name of issuer
                    name_elem = entry.find('.//{*}nameOfIssuer')
                    if name_elem is None:
                        name_elem = entry.find('.//nameOfIssuer')
                    holding['issuer_name'] = name_elem.text if name_elem is not None else ''

                    # Extract CUSIP
                    cusip_elem = entry.find('.//{*}cusip')
                    if cusip_elem is None:
                        cusip_elem = entry.find('.//cusip')
                    holding['cusip'] = cusip_elem.text if cusip_elem is not None else ''

                    # Extract value (in thousands)
                    value_elem = entry.find('.//{*}value')
                    if value_elem is None:
                        value_elem = entry.find('.//value')
                    holding['value'] = float(value_elem.text) * 1000 if value_elem is not None else 0

                    # Extract shares
                    shares_elem = entry.find('.//{*}sshPrnamt')
                    if shares_elem is None:
                        shares_elem = entry.find('.//sshPrnamt')
                    holding['shares'] = float(shares_elem.text) if shares_elem is not None else 0

                    # Extract share type
                    sh_type_elem = entry.find('.//{*}sshPrnamtType')
                    if sh_type_elem is None:
                        sh_type_elem = entry.find('.//sshPrnamtType')
                    holding['share_type'] = sh_type_elem.text if sh_type_elem is not None else 'SH'

                    holdings.append(holding)

                except Exception as e:
                    continue

            if not holdings:
                return pd.DataFrame()

            df = pd.DataFrame(holdings)

            # Calculate weights
            total_value = df['value'].sum()
            df['weight'] = df['value'] / total_value if total_value > 0 else 0

            return df

        except Exception as e:
            print(f"  Error parsing XML: {e}")
            return pd.DataFrame()

    def get_ticker_from_cusip(self, cusip: str, issuer_name: str) -> str:
        """
        Try to map CUSIP to ticker symbol

        Args:
            cusip: CUSIP identifier
            issuer_name: Company name

        Returns:
            Ticker symbol or None
        """
        # This is a simplified approach - in production, you'd use a CUSIP-to-ticker mapping service
        # For now, we'll use the issuer name to search

        # Clean up the name
        name = issuer_name.upper().strip()

        # Common name to ticker mappings for major holdings
        common_mappings = {
            'ALPHABET': 'GOOGL',
            'GOOGLE': 'GOOGL',
            'META PLATFORMS': 'META',
            'FACEBOOK': 'META',
            'MICROSOFT': 'MSFT',
            'APPLE': 'AAPL',
            'AMAZON': 'AMZN',
            'TESLA': 'TSLA',
            'NVIDIA': 'NVDA',
            'BERKSHIRE HATHAWAY': 'BRK.B',
            'JPMORGAN': 'JPM',
            'VISA': 'V',
            'MASTERCARD': 'MA',
            'NETFLIX': 'NFLX',
            'ADOBE': 'ADBE',
            'SALESFORCE': 'CRM',
            'ORACLE': 'ORCL',
            'INTEL': 'INTC',
            'CISCO': 'CSCO',
            'PAYPAL': 'PYPL',
            'WALT DISNEY': 'DIS',
            'NIKE': 'NKE',
            'MCDONALD': 'MCD',
            'COCA-COLA': 'KO',
            'PEPSI': 'PEP',
            'PROCTER & GAMBLE': 'PG',
            'HOME DEPOT': 'HD',
            'WALMART': 'WMT',
            'TARGET': 'TGT',
            'COSTCO': 'COST',
            'STARBUCKS': 'SBUX',
            'BOOKING': 'BKNG',
            'AIRBNB': 'ABNB',
            'UBER': 'UBER',
            'LYFT': 'LYFT',
            'TWITTER': 'TWTR',
            'SNAP': 'SNAP',
            'PINTEREST': 'PINS',
            'SPOTIFY': 'SPOT',
            'ROKU': 'ROKU',
            'ZOOM': 'ZM',
            'DOCUSIGN': 'DOCU',
            'SNOWFLAKE': 'SNOW',
            'PALANTIR': 'PLTR',
            'ROBLOX': 'RBLX',
            'UNITY': 'U',
        }

        # Check for matches
        for key, ticker in common_mappings.items():
            if key in name:
                return ticker

        # If no match, try extracting first word as potential ticker
        # This is very unreliable but better than nothing
        first_word = name.split()[0] if name else ''
        if len(first_word) <= 5 and first_word.isalpha():
            return first_word

        return None

    def get_historical_prices(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Get historical price data for a ticker

        Args:
            ticker: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with historical prices
        """
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(start=start_date, end=end_date)

            if len(hist) == 0:
                return None

            return hist

        except Exception as e:
            print(f"  Error fetching prices for {ticker}: {e}")
            return None

    def simulate_portfolio(self):
        """
        Run the full portfolio simulation
        """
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
        holdings = {}  # ticker -> shares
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

            # Filter to only those we could map
            holdings_df = holdings_df[holdings_df['ticker'].notna()].copy()
            print(f"  Mapped {len(holdings_df)} positions to tickers")

            if len(holdings_df) == 0:
                continue

            # Show top 10 holdings
            top_holdings = holdings_df.nlargest(10, 'weight')[['issuer_name', 'ticker', 'weight', 'value']]
            print("\n  Top 10 Holdings:")
            for _, row in top_holdings.iterrows():
                print(f"    {row['ticker']:6s} {row['issuer_name']:40s} {row['weight']*100:5.2f}% ${row['value']:>12,.0f}")

            # Get prices as of filing date
            filing_date = datetime.strptime(filing['filing_date'], '%Y-%m-%d')

            # Calculate target portfolio value (current cash + holdings value)
            current_portfolio_value = cash

            # Value current holdings at filing date
            for ticker, shares in holdings.items():
                try:
                    # Get price at filing date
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

            # Liquidate all current holdings
            cash = current_portfolio_value
            holdings = {}

            # Rebalance to match TCI's weights
            successful_purchases = 0
            failed_purchases = 0

            for _, row in holdings_df.iterrows():
                ticker = row['ticker']
                target_weight = row['weight']
                target_value = current_portfolio_value * target_weight

                # Get price at filing date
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
                        successful_purchases += 1
                    else:
                        failed_purchases += 1

                except Exception as e:
                    failed_purchases += 1

            print(f"  Rebalanced: {successful_purchases} successful, {failed_purchases} failed")

            # Record portfolio value
            portfolio_values.append({
                'date': filing['filing_date'],
                'report_date': filing['report_date'],
                'portfolio_value': current_portfolio_value,
                'cash': cash,
                'num_positions': len(holdings),
                'return': (current_portfolio_value / self.initial_capital - 1) * 100
            })

        # Convert to DataFrame
        self.portfolio_history = pd.DataFrame(portfolio_values)

        # Calculate final value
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
                # Calculate time period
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

    def plot_results(self):
        """Create visualization of portfolio performance"""
        if len(self.portfolio_history) == 0:
            print("No results to plot")
            return

        try:
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

            # Portfolio value over time
            dates = pd.to_datetime(self.portfolio_history['date'])
            values = self.portfolio_history['portfolio_value']

            ax1.plot(dates, values, 'b-', linewidth=2)
            ax1.set_title('TCI 13F Copy Portfolio - Value Over Time', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Date')
            ax1.set_ylabel('Portfolio Value ($)')
            ax1.grid(True, alpha=0.3)
            ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))

            # Cumulative return
            returns = self.portfolio_history['return']
            ax2.plot(dates, returns, 'g-', linewidth=2)
            ax2.set_title('Cumulative Return', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Date')
            ax2.set_ylabel('Return (%)')
            ax2.grid(True, alpha=0.3)
            ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)

            plt.tight_layout()
            plt.savefig('tci_portfolio_performance.png', dpi=300, bbox_inches='tight')
            print(f"Chart saved to: tci_portfolio_performance.png")

        except ImportError:
            print("matplotlib not available for plotting")


def main():
    """Main execution function"""

    # Create simulator
    simulator = TCI13FSimulator(
        cik="0001352624",  # TCI's CIK
        initial_capital=10_000_000  # Start with $10M
    )

    # Run simulation
    results = simulator.simulate_portfolio()

    # Save results
    if results is not None and len(results) > 0:
        simulator.save_results("tci_portfolio_results.csv")
        simulator.plot_results()

        print("\n" + "="*80)
        print("DETAILED RESULTS")
        print("="*80)
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()
