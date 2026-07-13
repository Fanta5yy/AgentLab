from shop.pricing import apply_discount


def test_applies_percentage_discount() -> None:
    assert apply_discount(100, 15) == 85


def test_zero_discount_keeps_price() -> None:
    assert apply_discount(49.5, 0) == 49.5


def test_full_discount_returns_zero() -> None:
    assert apply_discount(20, 100) == 0
