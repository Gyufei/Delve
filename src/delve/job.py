from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import InitErrorDetails, PydanticCustomError


class Salary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: float = Field(description="月薪下限，单位是千元，比如 25K 填 25")
    max: float = Field(description="月薪上限，单位是千元")
    months: int = Field(description="一年发几个月工资，比如 14 薪填 14；没写就填 12")


class JobPosting(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    title: str = Field(description="职位名称，比如「前端工程师」，不带城市和括号里的补充说明")
    company: str | None = Field(description="公司名称；没写就填 null")
    city: str | None = Field(description="工作城市，只写城市名，比如「杭州」；没写就填 null")
    salary: Salary | None = Field(description="薪资；面议或没写就填 null")
    min_years: int | None = Field(alias="minYears", description="至少要几年工作经验；不限或没写就填 null")
    education: Literal["不限", "大专", "本科", "硕士", "博士"] = Field(
        description="最低学历要求；没写就填「不限」"
    )
    skills: list[str] = Field(description="要求或加分的技能，比如 TypeScript、React")
    remote: bool = Field(description="能不能远程办公，部分时间远程也算")

    @model_validator(mode="after")
    def check_salary_range(self) -> "JobPosting":
        if self.salary and self.salary.min > self.salary.max:
            raise ValidationError.from_exception_data(
                "JobPosting",
                [
                    InitErrorDetails(
                        type=PydanticCustomError("value_error", "月薪下限不能高于上限"),
                        loc=("salary", "min"),
                        input=self.salary.min,
                    )
                ],
            )
        return self
