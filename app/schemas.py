"""Pydantic-схемы API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, EmailStr, Field


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6)
    role: str = Field(pattern="^(admin|manager|operator)$")


class UserOut(BaseModel):
    id: int
    email: str
    role: str
    is_active: bool
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class UserUpdate(BaseModel):
    role: Optional[str] = Field(default=None, pattern="^(admin|manager|operator)$")
    is_active: Optional[bool] = None


class BatchOut(BaseModel):
    id: int
    name: str
    source_type: str
    status: str
    error: Optional[str] = None
    created_by: Optional[int] = None
    created_at: Optional[datetime] = None
    processed_at: Optional[datetime] = None
    meta: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True


class PathImportRequest(BaseModel):
    path: str
    batch_name: Optional[str] = None
    recursive: bool = True


class ReportRequest(BaseModel):
    batch_id: Optional[int] = None
    folder_id: Optional[int] = None
    report_type: str = Field(default="pdf", pattern="^(pdf|xlsx)$")
    period_start: Optional[str] = None
    period_end: Optional[str] = None


class ReportOut(BaseModel):
    id: int
    report_type: str
    batch_id: Optional[int] = None
    folder_id: Optional[int] = None
    file_path: str
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class BrandCount(BaseModel):
    brand: str
    count: int


class FolderCount(BaseModel):
    folder_id: Optional[int] = None
    relative_path: str
    name: str
    count: int
    children: List["FolderCount"] = []


class BatchStats(BaseModel):
    batch_id: int
    total_images: int
    processed_images: int
    failed_images: int
    total_facings: int
    brands: List[BrandCount]
    folders: List[FolderCount]


FolderCount.model_rebuild()
