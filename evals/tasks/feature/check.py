import sys
sys.path.insert(0, sys.argv[1])
from orders import parse_orders
assert parse_orders("apple,3\nbanana,2\napple,1") == {"apple": 4, "banana": 2}
assert parse_orders("") == {}
assert parse_orders("# header\n\n Apple , 2 \nAPPLE,3") == {"apple": 5}
assert parse_orders("pear,x\npear,-1\npear,0\npear,2.5\npear,4") == {"pear": 4}
