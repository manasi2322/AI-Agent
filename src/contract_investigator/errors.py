"""Exception hierarchy.

Every error the pipeline raises on purpose is a ContractInvestigatorError, so the CLI
and the evaluation harness can catch one base class, log it with its `code`, and keep
going. Anything else is a bug and counts as an "unhandled crash" for objective O7.
"""


class ContractInvestigatorError(Exception):
    code = "error"


class ConfigError(ContractInvestigatorError):
    code = "config_error"


# --- Input validation (stage 1: ingest) -------------------------------------------
class InputValidationError(ContractInvestigatorError):
    code = "invalid_input"


class EmptyDocumentError(InputValidationError):
    code = "empty_document"


class DocumentTooLargeError(InputValidationError):
    code = "document_too_large"


class UnsupportedFormatError(InputValidationError):
    code = "unsupported_format"


class DecodingError(InputValidationError):
    code = "decoding_error"


class InvalidQuestionError(InputValidationError):
    code = "invalid_question"


# --- Model calls --------------------------------------------------------------------
class LLMError(ContractInvestigatorError):
    code = "llm_error"


class LLMUnavailableError(LLMError):
    """API unreachable, rate-limited or erroring after the SDK's own retries."""

    code = "llm_unavailable"


class LLMRefusalError(LLMError):
    code = "llm_refusal"


class LLMOutputError(LLMError):
    """Response was truncated, empty, or did not match the expected schema."""

    code = "llm_bad_output"
