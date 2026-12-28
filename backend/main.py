import yfinance as yf

from forecast import YAHOO_ERRORS, TickerError, YahooUnavailableError, forecast

POPULAR_STOCKS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B", "JPM", "V"]


class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    CYAN = "\033[38;5;153m"     # pastel sky
    BLUE = "\033[38;5;147m"     # pastel lavender
    GREEN = "\033[38;5;121m"    # pastel mint
    YELLOW = "\033[38;5;223m"   # pastel peach
    RED = "\033[38;5;217m"      # pastel rose
    MAGENTA = "\033[38;5;183m"  # pastel lilac


def style(text: str, color: str) -> str:
    return f"{color}{text}{C.RESET}"


def print_header():
    width = 54
    print(style(f"╔{'═' * width}╗", C.BLUE))
    print(style(f"║{'Welcome'.center(width)}║", C.MAGENTA))
    print(style(f"║{'Stock Market Predictor'.center(width)}║", C.BOLD + C.CYAN))
    print(style(f"║{'Command-line interface'.center(width)}║", C.GREEN))
    print(style(f"╚{'═' * width}╝", C.BLUE))
    print()

def get_popular_stocks():
    """Display popular stocks with their names."""
    print(style("Popular Stocks", C.BOLD + C.CYAN))
    for i, ticker in enumerate(POPULAR_STOCKS):
        try:
            name = yf.Ticker(ticker).info.get("longName")
        except YAHOO_ERRORS:
            name = "name unavailable"
        print(f"{style(f'{i+1}.) {ticker}', C.YELLOW)} - {name}")
    
def main():
    print_header()

    while True:
        print(style("======================", C.BLUE))
        print(style("1. Predict Price Range", C.GREEN))
        print(style("2. Get Popular Stocks", C.GREEN))
        print(style("3. Exit", C.GREEN))
        print(style("======================", C.BLUE))
        choice = input(style("Enter your choice: ", C.YELLOW))
        match choice:
            case "1":
            # Ask for stock symbol
                stock_symbol = input(style("Enter stock/ticker symbol(e.g. AAPL or META): ", C.YELLOW))
                try:
                    result = forecast(stock_symbol)
                except (TickerError, YahooUnavailableError) as err:
                    print(style(str(err), C.RED))
                    continue

                decimals = 2 if result.last_close >= 10 else 4
                print(
                    style(f"Last Close: {result.last_close:.{decimals}f} ({result.last_close_date})", C.CYAN)
                    + " | "
                    + style(f"Next Close: {result.low:.{decimals}f} to {result.high:.{decimals}f}", C.GREEN)
                    + " | "
                    + style(f"Past ranges held: {result.range_held:.0%} (target 90%)", C.YELLOW)
                    + " | "
                    + style(f"Range score: {result.range_score:.2f}, simple 20-day range: {result.simple_range_score:.2f} (lower is better)", C.MAGENTA)
                    + "\n"
                )
                if result.warning:
                    print(style(result.warning, C.RED))

            case "2":
                get_popular_stocks()
            case "3":
                print(style('Thank you!', C.CYAN))
                exit()
            case _:
                print(style("Invalid choice", C.RED))
                continue


if __name__ == "__main__":
    main()