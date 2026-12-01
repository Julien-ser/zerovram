def parse_orders(text):
    """Parse order lines and return total quantity per item.

    Each non-empty line looks like "<item>,<quantity>" (for example "apple,3").
    - Ignore blank lines and lines starting with '#'.
    - Strip spaces around the item and the quantity; item names are case-insensitive (store them lowercase).
    - Skip lines whose quantity is not a whole number, or is zero or negative.
    - Return a dict {item: total_quantity}, summing repeated items.
    """
    raise NotImplementedError
