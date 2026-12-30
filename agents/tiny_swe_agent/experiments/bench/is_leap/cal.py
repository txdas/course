def is_leap(year):
    """判断是否闰年：能被4整除且不能被100整除，或者能被400整除。"""
    return year % 4 == 0 and year % 100 != 0
