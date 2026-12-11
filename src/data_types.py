from typing import TypedDict

import pandera.pandas as pa
from pandera.typing import Series


class SalaryRange(TypedDict):
    min: float | None
    max: float | None


class JobSchema(pa.DataFrameModel):
    """Schema of the job postings DataFrame loaded from the JSON Lines file."""

    id: Series[str] = pa.Field(unique=True)
    company_id: Series[str]
    taxonomy_name: Series[str]
    name: Series[str]
    cities: Series[list[str]]
    provinces: Series[list[str]]
    regions: Series[list[str]]
    nations: Series[list[str]]
    languages: Series[list[str]]
    targets: Series[list[str]]
    smart_working: Series[str]
    collar: Series[str | None]
    hours: Series[str]
    contract: Series[str]
    experience: Series[str]
    skills: Series[list[str]]
    business_units: Series[list[str]]
    description: Series[str]
    yearly_salary_range: Series[SalaryRange]
    yearly_salary: Series[float] = pa.Field(nullable=True, ge=0)
    courses: Series[list[str]]
    company_sectors: Series[list[str]]

    class Config(pa.DataFrameModel.Config):
        strict = True
