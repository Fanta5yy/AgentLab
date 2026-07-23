from shop.pricing import apply_discount


def test_percentage_discount() -> None:
    assert apply_discount(100, 15) == 85
