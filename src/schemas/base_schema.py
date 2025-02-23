"""Base schema models and mixins."""

from uuid import UUID
from pydantic import BaseModel, field_serializer


class UUIDSerializerMixin(BaseModel):
    """Mixin that provides UUID serialization to string."""

    @field_serializer("*", when_used="json-unless-none")
    def serialize_uuid(self, v, _info):
        """Serialize any UUID field to string when serializing to JSON."""
        if isinstance(v, UUID):
            return str(v)
        return v
