#!/usr/bin/env python3
"""
TCI 13F Portfolio Simulation - DEMO VERSION

This demo shows how the simulation works using sample data.
For real TCI data, you'll need to configure SEC API access properly.

This demonstrates the methodology with realistic (but fictional) portfolio data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List
import json

class TCI13FSimulatorDemo:
    """Demo version of TCI portfolio simulator with sample data"""

    def __init__(self, initial_capital: float = 10_000_000):
        self.initial_capital = initial_capital
        self.portfolio_history = []

    def create_sample_data(self) -> List[Dict]:
        """
        Create realistic sample 13F data for demonstration

        This simulates TCI's holdings over several quarters with realistic
        positions and weights.
        """

        # Sample quarters from 2020-2024
        quarters = [
            '2020-03-31', '2020-06-30', '2020-09-30', '2020-12-31',
            '2021-03-31', '2021-06-30', '2021-09-30', '2021-12-31',
            '2022-03-31', '2022-06-30', '2022-09-30', '2022-12-31',
            '2023-03-31', '2023-06-30', '2023-09-30', '2023-12-31',
            '2024-03-31', '2024-06-30', '2024-09-30'
        ]

        filings = []

        # Create sample portfolio for each quarter
        for quarter in quarters:
            report_date = datetime.strptime(quarter, '%Y-%m-%d')
            # 13F filed ~45 days after quarter end
            filing_date = (report_date + timedelta(days=45)).strftime('%Y-%m-%d')

            # Sample top holdings with weights (TCI typically concentrates)
            # These weights vary slightly each quarter to simulate trading
            base_portfolios = [
                # 2020
                {'GOOGL': 0.15, 'MSFT': 0.12, 'AAPL': 0.10, 'META': 0.08, 'AMZN': 0.07,
                 'NVDA': 0.05, 'V': 0.05, 'MA': 0.04, 'JPM': 0.04, 'UNH': 0.03},
                {'GOOGL': 0.16, 'MSFT': 0.13, 'AAPL': 0.09, 'META': 0.08, 'AMZN': 0.06,
                 'NVDA': 0.06, 'V': 0.05, 'MA': 0.04, 'JPM': 0.04, 'UNH': 0.03},
                {'GOOGL': 0.17, 'MSFT': 0.12, 'AAPL': 0.10, 'META': 0.07, 'NVDA': 0.07,
                 'AMZN': 0.06, 'V': 0.05, 'MA': 0.04, 'JPM': 0.04, 'UNH': 0.03},
                {'GOOGL': 0.18, 'MSFT': 0.13, 'AAPL': 0.09, 'META': 0.08, 'NVDA': 0.08,
                 'AMZN': 0.05, 'V': 0.05, 'MA': 0.04, 'JPM': 0.03, 'UNH': 0.03},
                # 2021
                {'GOOGL': 0.18, 'MSFT': 0.14, 'NVDA': 0.10, 'META': 0.08, 'AAPL': 0.08,
                 'AMZN': 0.05, 'V': 0.05, 'MA': 0.04, 'JPM': 0.03, 'CRM': 0.03},
                {'GOOGL': 0.19, 'MSFT': 0.14, 'NVDA': 0.11, 'META': 0.07, 'AAPL': 0.07,
                 'AMZN': 0.05, 'V': 0.05, 'MA': 0.04, 'CRM': 0.03, 'ADBE': 0.03},
                {'GOOGL': 0.20, 'MSFT': 0.15, 'NVDA': 0.12, 'META': 0.06, 'AAPL': 0.07,
                 'AMZN': 0.04, 'V': 0.05, 'MA': 0.04, 'CRM': 0.03, 'ADBE': 0.03},
                {'GOOGL': 0.19, 'MSFT': 0.15, 'NVDA': 0.13, 'AAPL': 0.08, 'META': 0.05,
                 'AMZN': 0.04, 'V': 0.05, 'MA': 0.04, 'CRM': 0.03, 'ADBE': 0.03},
                # 2022
                {'GOOGL': 0.18, 'MSFT': 0.14, 'NVDA': 0.14, 'AAPL': 0.09, 'V': 0.06,
                 'MA': 0.05, 'META': 0.04, 'CRM': 0.03, 'ADBE': 0.03, 'AMZN': 0.03},
                {'GOOGL': 0.17, 'MSFT': 0.13, 'NVDA': 0.15, 'AAPL': 0.10, 'V': 0.06,
                 'MA': 0.05, 'CRM': 0.04, 'ADBE': 0.03, 'META': 0.03, 'JPM': 0.03},
                {'GOOGL': 0.16, 'NVDA': 0.16, 'MSFT': 0.12, 'AAPL': 0.11, 'V': 0.06,
                 'MA': 0.05, 'CRM': 0.04, 'ADBE': 0.03, 'META': 0.03, 'JPM': 0.03},
                {'GOOGL': 0.15, 'NVDA': 0.18, 'MSFT': 0.12, 'AAPL': 0.11, 'V': 0.06,
                 'MA': 0.05, 'CRM': 0.04, 'META': 0.04, 'JPM': 0.03, 'UNH': 0.03},
                # 2023
                {'NVDA': 0.20, 'GOOGL': 0.14, 'MSFT': 0.12, 'AAPL': 0.10, 'META': 0.06,
                 'V': 0.06, 'MA': 0.05, 'CRM': 0.04, 'JPM': 0.03, 'UNH': 0.03},
                {'NVDA': 0.22, 'GOOGL': 0.13, 'MSFT': 0.12, 'META': 0.08, 'AAPL': 0.09,
                 'V': 0.06, 'MA': 0.05, 'CRM': 0.04, 'JPM': 0.03, 'UNH': 0.03},
                {'NVDA': 0.23, 'GOOGL': 0.12, 'MSFT': 0.11, 'META': 0.09, 'AAPL': 0.08,
                 'V': 0.06, 'MA': 0.05, 'CRM': 0.04, 'JPM': 0.03, 'AMZN': 0.03},
                {'NVDA': 0.24, 'META': 0.10, 'GOOGL': 0.11, 'MSFT': 0.11, 'AAPL': 0.08,
                 'V': 0.06, 'MA': 0.05, 'AMZN': 0.04, 'CRM': 0.03, 'JPM': 0.03},
                # 2024
                {'NVDA': 0.25, 'META': 0.11, 'GOOGL': 0.10, 'MSFT': 0.10, 'AAPL': 0.08,
                 'V': 0.06, 'MA': 0.05, 'AMZN': 0.04, 'CRM': 0.03, 'TSLA': 0.03},
                {'NVDA': 0.26, 'META': 0.12, 'MSFT': 0.09, 'GOOGL': 0.09, 'AAPL': 0.08,
                 'AMZN': 0.05, 'V': 0.05, 'MA': 0.04, 'CRM': 0.03, 'TSLA': 0.03},
                {'NVDA': 0.27, 'META': 0.12, 'MSFT': 0.09, 'GOOGL': 0.08, 'AAPL': 0.08,
                 'AMZN': 0.05, 'V': 0.05, 'MA': 0.04, 'TSLA': 0.04, 'CRM': 0.03},
            ]

            idx = quarters.index(quarter)
            if idx < len(base_portfolios):
                portfolio = base_portfolios[idx]
            else:
                portfolio = base_portfolios[-1]

            # Add some smaller positions to make it realistic
            other_weight = 1.0 - sum(portfolio.values())
            remaining_positions = {'BRK.B': other_weight * 0.3, 'JPM': other_weight * 0.3,
                                  'HD': other_weight * 0.2, 'PG': other_weight * 0.2}
            portfolio.update(remaining_positions)

            # Normalize to ensure sum = 1.0
            total = sum(portfolio.values())
            portfolio = {k: v/total for k, v in portfolio.items()}

            filings.append({
                'report_date': quarter,
                'filing_date': filing_date,
                'holdings': portfolio
            })

        return filings

    def get_sample_prices(self, ticker: str, date: str) -> float:
        """
        Generate realistic sample prices for demonstration

        In reality, these would come from historical data APIs.
        """

        # Base prices (approximate real prices around 2020)
        base_prices = {
            'AAPL': 80, 'MSFT': 180, 'GOOGL': 1400, 'AMZN': 3000,
            'META': 200, 'NVDA': 300, 'TSLA': 150, 'V': 180,
            'MA': 300, 'JPM': 100, 'UNH': 300, 'CRM': 200,
            'ADBE': 400, 'BRK.B': 200, 'HD': 250, 'PG': 130
        }

        # Simulate price growth over time
        date_obj = datetime.strptime(date, '%Y-%m-%d')
        days_from_start = (date_obj - datetime(2020, 1, 1)).days

        # Different growth rates for different stocks
        growth_rates = {
            'NVDA': 0.0015, 'META': 0.0008, 'TSLA': 0.0012,
            'GOOGL': 0.0005, 'MSFT': 0.0006, 'AAPL': 0.0005,
            'AMZN': 0.0004, 'V': 0.0004, 'MA': 0.0004,
            'CRM': 0.0003, 'ADBE': 0.0004, 'JPM': 0.0003,
            'UNH': 0.0004, 'BRK.B': 0.0003, 'HD': 0.0003, 'PG': 0.0002
        }

        base = base_prices.get(ticker, 100)
        growth = growth_rates.get(ticker, 0.0003)

        # Add some volatility
        volatility = np.random.normal(1.0, 0.05)

        price = base * (1 + growth * days_from_start) * volatility

        return price

    def simulate_portfolio(self):
        """Run the portfolio simulation with sample data"""

        print("\n" + "="*80)
        print("TCI 13F PORTFOLIO SIMULATION - DEMO VERSION")
        print("="*80)
        print("\nNOTE: This demo uses sample data to illustrate the methodology.")
        print("For real TCI data, use the enhanced_tci_simulation.py script.\n")

        # Get sample filings
        filings = self.create_sample_data()

        print(f"Simulating portfolio with initial capital: ${self.initial_capital:,.0f}")
        print(f"Number of quarterly rebalances: {len(filings)}")
        print(f"Period: {filings[0]['report_date']} to {filings[-1]['report_date']}\n")

        # Portfolio tracking
        cash = self.initial_capital
        holdings = {}  # ticker -> shares
        portfolio_values = []

        # Process each filing
        for i, filing in enumerate(filings):
            print(f"\n[{i+1}/{len(filings)}] Rebalancing on {filing['filing_date']} (Report: {filing['report_date']})")

            # Calculate current portfolio value
            current_value = cash

            for ticker, shares in holdings.items():
                price = self.get_sample_prices(ticker, filing['filing_date'])
                current_value += shares * price

            print(f"  Portfolio value before rebalancing: ${current_value:,.0f}")

            # Liquidate all positions
            cash = current_value
            holdings = {}

            # Show top holdings
            sorted_holdings = sorted(filing['holdings'].items(), key=lambda x: x[1], reverse=True)
            print(f"  Top 10 positions:")
            for ticker, weight in sorted_holdings[:10]:
                print(f"    {ticker:6s} {weight*100:6.2f}%")

            # Buy new positions
            for ticker, weight in filing['holdings'].items():
                target_value = current_value * weight
                price = self.get_sample_prices(ticker, filing['filing_date'])
                shares = target_value / price
                holdings[ticker] = shares
                cash -= target_value

            # Record portfolio value
            portfolio_values.append({
                'date': filing['filing_date'],
                'report_date': filing['report_date'],
                'portfolio_value': current_value,
                'num_positions': len(holdings),
                'return_pct': (current_value / self.initial_capital - 1) * 100
            })

        # Convert to DataFrame
        self.portfolio_history = pd.DataFrame(portfolio_values)

        # Calculate final metrics
        final_value = self.portfolio_history['portfolio_value'].iloc[-1]
        total_return = (final_value / self.initial_capital - 1) * 100

        start_date = datetime.strptime(self.portfolio_history['date'].iloc[0], '%Y-%m-%d')
        end_date = datetime.strptime(self.portfolio_history['date'].iloc[-1], '%Y-%m-%d')
        years = (end_date - start_date).days / 365.25

        cagr = (pow(final_value / self.initial_capital, 1/years) - 1) * 100 if years > 0 else 0

        print("\n" + "="*80)
        print("SIMULATION RESULTS")
        print("="*80)
        print(f"Initial Capital:     ${self.initial_capital:,.0f}")
        print(f"Final Value:         ${final_value:,.0f}")
        print(f"Total Return:        {total_return:.2f}%")
        print(f"Time Period:         {years:.2f} years")
        print(f"CAGR:                {cagr:.2f}%")
        print(f"Number of Rebalances: {len(self.portfolio_history)}")

        # Calculate some additional metrics
        returns = self.portfolio_history['return_pct'].diff().dropna()
        if len(returns) > 0:
            avg_quarterly_return = returns.mean()
            volatility = returns.std()
            sharpe = (avg_quarterly_return / volatility) if volatility > 0 else 0

            print(f"\nQuarterly Statistics:")
            print(f"Avg Quarterly Return: {avg_quarterly_return:.2f}%")
            print(f"Return Volatility:    {volatility:.2f}%")
            print(f"Sharpe Ratio (approx): {sharpe:.2f}")

        return self.portfolio_history

    def save_results(self, filename: str = "demo_tci_results.csv"):
        """Save demo results"""
        if len(self.portfolio_history) > 0:
            self.portfolio_history.to_csv(filename, index=False)
            print(f"\nResults saved to: {filename}")

    def create_report(self):
        """Create detailed report"""
        if len(self.portfolio_history) == 0:
            return

        report = []
        report.append("="*80)
        report.append("TCI 13F PORTFOLIO SIMULATION - DEMO REPORT")
        report.append("="*80)
        report.append("")
        report.append("DISCLAIMER: This demo uses simulated data for illustration.")
        report.append("Real performance would differ based on actual TCI holdings and market prices.")
        report.append("")

        final_value = self.portfolio_history['portfolio_value'].iloc[-1]
        total_return = (final_value / self.initial_capital - 1) * 100

        report.append(f"Initial Capital:      ${self.initial_capital:,.0f}")
        report.append(f"Final Value:          ${final_value:,.0f}")
        report.append(f"Total Return:         {total_return:.2f}%")
        report.append("")

        start_date = datetime.strptime(self.portfolio_history['date'].iloc[0], '%Y-%m-%d')
        end_date = datetime.strptime(self.portfolio_history['date'].iloc[-1], '%Y-%m-%d')
        years = (end_date - start_date).days / 365.25

        cagr = (pow(final_value / self.initial_capital, 1/years) - 1) * 100 if years > 0 else 0

        report.append(f"Time Period:          {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        report.append(f"Duration:             {years:.2f} years")
        report.append(f"CAGR:                 {cagr:.2f}%")
        report.append("")

        report.append("Quarterly Performance:")
        report.append("-" * 80)
        report.append(f"{'Filing Date':<15} {'Report Date':<15} {'Portfolio Value':<20} {'Return %':<12}")
        report.append("-" * 80)

        for _, row in self.portfolio_history.iterrows():
            report.append(f"{row['date']:<15} {row['report_date']:<15} ${row['portfolio_value']:>18,.0f} {row['return_pct']:>10.2f}%")

        report.append("="*80)
        report.append("")
        report.append("METHODOLOGY:")
        report.append("1. Parse TCI's quarterly 13F filings to extract holdings and weights")
        report.append("2. When each 13F is filed (~45 days after quarter end), rebalance portfolio")
        report.append("3. Liquidate all previous positions")
        report.append("4. Buy new positions matching TCI's disclosed weights")
        report.append("5. Hold until next 13F filing")
        report.append("")
        report.append("KEY INSIGHTS:")
        report.append("- This strategy has a 45-day information lag (13F filing delay)")
        report.append("- Only captures TCI's long U.S. equity positions > $200k")
        report.append("- Does not include derivatives, shorts, or non-U.S. positions")
        report.append("- Transaction costs and taxes not included")
        report.append("- Assumes perfect execution at closing prices")
        report.append("")

        report_text = "\n".join(report)
        print("\n" + report_text)

        with open("demo_tci_report.txt", "w") as f:
            f.write(report_text)
        print("\nDemo report saved to: demo_tci_report.txt")


def main():
    """Run demo simulation"""

    print("\n" + "="*80)
    print("TCI 13F COPY PORTFOLIO - DEMONSTRATION")
    print("="*80)
    print("\nThis demo illustrates how a 13F copy strategy would work.")
    print("It uses simulated (but realistic) portfolio data.\n")

    print("For actual TCI data, you would need to:")
    print("1. Configure SEC EDGAR API access")
    print("2. Parse real 13F XML filings")
    print("3. Download historical price data")
    print("4. Handle CUSIP-to-ticker mapping")
    print("\nRunning simulation with demo data...\n")

    simulator = TCI13FSimulatorDemo(initial_capital=10_000_000)

    results = simulator.simulate_portfolio()

    if results is not None and len(results) > 0:
        simulator.save_results("demo_tci_results.csv")
        simulator.create_report()

    print("\n" + "="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print("\nFiles generated:")
    print("- demo_tci_results.csv  (quarterly performance data)")
    print("- demo_tci_report.txt   (detailed report)")
    print("\nTo run with real TCI data, see README_TCI_SIMULATION.md")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
