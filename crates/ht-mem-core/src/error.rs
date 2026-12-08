use thiserror::Error;

#[derive(Debug, Error)]
pub enum HtMemError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("invalid state: {0}")]
    InvalidState(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("format error: {0}")]
    Format(String),
    #[error("leakage detected: {0}")]
    Leakage(String),
}

pub type Result<T> = std::result::Result<T, HtMemError>;
