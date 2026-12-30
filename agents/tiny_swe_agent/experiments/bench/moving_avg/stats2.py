def moving_average(nums, w):
    """长度为 w 的滑动窗口平均值列表。"""
    return [sum(nums[i:i + w]) / w for i in range(len(nums) - w)]
