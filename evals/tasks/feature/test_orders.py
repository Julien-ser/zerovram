from orders import parse_orders

assert parse_orders("apple,3\nbanana,2\napple,1") == {"apple": 4, "banana": 2}
print("ok")
