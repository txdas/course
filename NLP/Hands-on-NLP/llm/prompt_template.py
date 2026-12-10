# prompt_template.py
import re
from dataclasses import dataclass, field

_VAR = re.compile(r"\$\{(\w+)\}")

@dataclass
class PromptTemplate:
    name: str
    versions: dict[str, str] = field(default_factory=dict)   # 版本号 -> 模板文本
    default: str | None = None                                # 默认使用的版本

    def register(self, version: str, template: str, make_default: bool = True):
        """登记一个版本；同一版本号不允许覆盖，避免悄悄改掉已测试过的提示。"""
        if version in self.versions:
            raise ValueError(f"版本 {version} 已存在，请使用新的版本号")
        self.versions[version] = template
        if make_default or self.default is None:
            self.default = version
        return self

    def variables(self, version: str | None = None) -> set[str]:
        """返回某版本模板中需要的变量名集合。"""
        return set(_VAR.findall(self.versions[version or self.default]))

    def render(self, version: str | None = None, **values) -> str:
        v = version or self.default
        template = self.versions[v]
        need = set(_VAR.findall(template))
        missing = need - values.keys()
        if missing:
            raise KeyError(f"提示 {self.name}@{v} 缺少变量: {sorted(missing)}")
        return _VAR.sub(lambda m: str(values[m.group(1)]), template)