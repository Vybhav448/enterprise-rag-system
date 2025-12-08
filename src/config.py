"""
Configuration Management Module for Enterprise RAG System

This module provides a robust configuration management system that:
- Loads and validates YAML configuration files
- Supports environment variable overrides
- Provides typed access to configuration values
- Handles multiple environment profiles (dev, prod, test)
- Includes comprehensive error handling and logging

Example YAML Structure:
    # config.yaml
    embeddings:
        model_name: "sentence-transformers/all-MiniLM-L6-v2"
        dimension: 384
        device: "cuda"
    
    retriever:
        bm25_weight: 0.5
        semantic_weight: 0.5
        top_k: 10
    
    llm:
        model_name: "meta-llama/Llama-2-7b-hf"
        temperature: 0.7
        max_tokens: 512
    
    api:
        host: "0.0.0.0"
        port: 8000
        debug: false
    
    logging:
        level: "INFO"
        format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
"""

import os
import logging
from typing import Any, Dict, Optional, List, Union
from pathlib import Path
import json

try:
    import yaml
except ImportError:
    raise ImportError("PyYAML is required. Install with: pip install pyyaml")


# Configure logging for the config module
logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Base exception for configuration-related errors."""
    pass


class ConfigFileNotFoundError(ConfigError):
    """Exception raised when configuration file is not found."""
    pass


class ConfigValidationError(ConfigError):
    """Exception raised when configuration validation fails."""
    pass


class ConfigKeyError(ConfigError):
    """Exception raised when accessing non-existent configuration key."""
    pass


class ConfigManager:
    """
    Enterprise-grade configuration manager for RAG system.
    
    Handles loading, validation, and runtime override of configuration settings.
    Supports nested key access using dot notation and environment variable overrides.
    
    Attributes:
        _config (Dict[str, Any]): Internal configuration dictionary
        _config_path (Path): Path to loaded configuration file
        _environment (str): Current environment (dev, prod, test)
        _required_keys (List[str]): List of required configuration keys
    """
    
    # Default configuration structure with sensible defaults
    _DEFAULTS = {
        "embeddings": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "dimension": 384,
            "device": "cuda",
            "batch_size": 32,
        },
        "retriever": {
            "bm25_weight": 0.5,
            "semantic_weight": 0.5,
            "top_k": 10,
            "min_score": 0.0,
        },
        "llm": {
            "model_name": "meta-llama/Llama-2-7b-hf",
            "temperature": 0.7,
            "max_tokens": 512,
            "top_p": 0.95,
        },
        "api": {
            "host": "0.0.0.0",
            "port": 8000,
            "debug": False,
            "workers": 4,
        },
        "logging": {
            "level": "INFO",
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        },
        "storage": {
            "type": "faiss",
            "index_path": "./data/faiss_index",
            "metadata_path": "./data/metadata.json",
        },
        "document_processing": {
            "chunk_size": 512,
            "chunk_overlap": 50,
            "supported_formats": [".pdf", ".txt", ".md", ".docx"],
        },
    }
    
    # Type hints for configuration validation
    _TYPE_HINTS = {
        "embeddings.model_name": str,
        "embeddings.dimension": int,
        "embeddings.device": str,
        "embeddings.batch_size": int,
        "retriever.bm25_weight": (int, float),
        "retriever.semantic_weight": (int, float),
        "retriever.top_k": int,
        "retriever.min_score": (int, float),
        "llm.model_name": str,
        "llm.temperature": (int, float),
        "llm.max_tokens": int,
        "llm.top_p": (int, float),
        "api.host": str,
        "api.port": int,
        "api.debug": bool,
        "api.workers": int,
        "logging.level": str,
        "logging.format": str,
        "storage.type": str,
        "storage.index_path": str,
        "storage.metadata_path": str,
        "document_processing.chunk_size": int,
        "document_processing.chunk_overlap": int,
    }
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        environment: str = "dev",
        required_keys: Optional[List[str]] = None
    ) -> None:
        """
        Initialize ConfigManager with optional configuration file.
        
        Args:
            config_path (str, optional): Path to YAML configuration file.
                If None, uses defaults and environment variables only.
            environment (str): Environment type (dev, prod, test). Defaults to "dev".
            required_keys (List[str], optional): List of required configuration keys
                in dot notation (e.g., "llm.model_name").
        
        Raises:
            ConfigFileNotFoundError: If config_path is provided but file doesn't exist.
            ConfigValidationError: If required keys are missing after initialization.
        """
        self._config: Dict[str, Any] = self._deep_copy(self._DEFAULTS)
        self._config_path: Optional[Path] = None
        self._environment: str = environment
        self._required_keys: List[str] = required_keys or []
        
        logger.info(f"Initializing ConfigManager for environment: {environment}")
        
        # Load from YAML if provided
        if config_path:
            self._load_yaml(config_path)
        
        # Override with environment variables
        self._load_from_env()
        
        # Validate configuration
        if self._required_keys:
            self.validate()
        
        logger.info("ConfigManager initialized successfully")
    
    def _load_yaml(self, config_path: str) -> None:
        """
        Load configuration from YAML file.
        
        Args:
            config_path (str): Path to YAML configuration file.
        
        Raises:
            ConfigFileNotFoundError: If file doesn't exist.
            ConfigValidationError: If YAML parsing fails.
        """
        path = Path(config_path)
        
        if not path.exists():
            error_msg = f"Configuration file not found: {path.absolute()}"
            logger.error(error_msg)
            raise ConfigFileNotFoundError(error_msg)
        
        try:
            with open(path, "r", encoding="utf-8") as f:
                yaml_config = yaml.safe_load(f)
            
            if yaml_config is None:
                yaml_config = {}
            
            # Deep merge loaded config with defaults
            self._config = self._deep_merge(self._DEFAULTS, yaml_config)
            self._config_path = path
            
            logger.info(f"Successfully loaded configuration from: {path.absolute()}")
        
        except yaml.YAMLError as e:
            error_msg = f"Failed to parse YAML configuration: {str(e)}"
            logger.error(error_msg)
            raise ConfigValidationError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error loading configuration: {str(e)}"
            logger.error(error_msg)
            raise ConfigError(error_msg)
    
    def _load_from_env(self) -> None:
        """
        Override configuration values with environment variables.
        
        Environment variables should follow the pattern:
        RAG_{SECTION}_{KEY} (e.g., RAG_LLM_TEMPERATURE=0.5)
        """
        env_prefix = "RAG_"
        
        for env_var, value in os.environ.items():
            if not env_var.startswith(env_prefix):
                continue
            
            # Parse environment variable name
            parts = env_var[len(env_prefix):].lower().split("_")
            if len(parts) < 2:
                continue
            
            key_path = ".".join(parts)
            
            try:
                # Set the value, with type conversion
                self._set_with_type_conversion(key_path, value)
                logger.debug(f"Overriding config from environment: {env_var}")
            except Exception as e:
                logger.warning(f"Failed to set config from {env_var}: {str(e)}")
    
    def _set_with_type_conversion(self, key_path: str, value: str) -> None:
        """
        Set configuration value with automatic type conversion.
        
        Args:
            key_path (str): Dot-notation key path (e.g., "llm.temperature")
            value (str): Value from environment variable
        """
        if key_path not in self._TYPE_HINTS:
            return
        
        expected_type = self._TYPE_HINTS[key_path]
        converted_value: Any = value
        
        # Convert value based on expected type
        if expected_type == bool:
            converted_value = value.lower() in ("true", "1", "yes")
        elif expected_type == int:
            converted_value = int(value)
        elif expected_type in ((int, float), (float, int)):
            try:
                converted_value = int(value)
            except ValueError:
                converted_value = float(value)
        # str type is used as-is
        
        self.set(key_path, converted_value)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation for nested access.
        
        Args:
            key (str): Configuration key in dot notation (e.g., "llm.model_name").
            default (Any): Default value if key doesn't exist.
        
        Returns:
            Any: Configuration value or default if not found.
        
        Raises:
            ConfigKeyError: If key not found and no default provided.
        
        Examples:
            >>> config.get("llm.model_name")
            "meta-llama/Llama-2-7b-hf"
            >>> config.get("nonexistent.key", "default_value")
            "default_value"
        """
        keys = key.split(".")
        current = self._config
        
        try:
            for k in keys:
                current = current[k]
            return current
        except (KeyError, TypeError):
            if default is not None:
                logger.debug(f"Key '{key}' not found, returning default: {default}")
                return default
            
            error_msg = f"Configuration key not found: {key}"
            logger.error(error_msg)
            raise ConfigKeyError(error_msg)
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation for nested keys.
        
        Args:
            key (str): Configuration key in dot notation (e.g., "llm.temperature").
            value (Any): Value to set.
        
        Raises:
            ConfigKeyError: If parent key path doesn't exist.
        
        Examples:
            >>> config.set("llm.temperature", 0.9)
            >>> config.get("llm.temperature")
            0.9
        """
        keys = key.split(".")
        current = self._config
        
        try:
            # Navigate to parent
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            
            # Set the value
            current[keys[-1]] = value
            logger.debug(f"Set configuration: {key} = {value}")
        
        except (KeyError, TypeError) as e:
            error_msg = f"Failed to set configuration key '{key}': {str(e)}"
            logger.error(error_msg)
            raise ConfigKeyError(error_msg)
    
    def validate(self) -> None:
        """
        Validate that all required configuration keys are present.
        
        Raises:
            ConfigValidationError: If any required key is missing.
        
        Examples:
            >>> config = ConfigManager(required_keys=["llm.model_name", "api.port"])
            >>> config.validate()  # Raises if keys are missing
        """
        missing_keys = []
        
        for key in self._required_keys:
            try:
                self.get(key)
            except ConfigKeyError:
                missing_keys.append(key)
        
        if missing_keys:
            error_msg = f"Missing required configuration keys: {', '.join(missing_keys)}"
            logger.error(error_msg)
            raise ConfigValidationError(error_msg)
        
        logger.info("Configuration validation passed")
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section.
        
        Args:
            section (str): Section name (e.g., "llm", "embeddings").
        
        Returns:
            Dict[str, Any]: Configuration dictionary for the section.
        
        Raises:
            ConfigKeyError: If section doesn't exist.
        
        Examples:
            >>> llm_config = config.get_section("llm")
            >>> llm_config["model_name"]
            "meta-llama/Llama-2-7b-hf"
        """
        try:
            return self._config[section]
        except KeyError:
            error_msg = f"Configuration section not found: {section}"
            logger.error(error_msg)
            raise ConfigKeyError(error_msg)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Export configuration as dictionary (deep copy).
        
        Returns:
            Dict[str, Any]: Complete configuration dictionary.
        
        Examples:
            >>> config_dict = config.to_dict()
            >>> json.dumps(config_dict, indent=2)
        """
        return self._deep_copy(self._config)
    
    def to_json(self, pretty: bool = True) -> str:
        """
        Export configuration as JSON string.
        
        Args:
            pretty (bool): Whether to pretty-print JSON. Defaults to True.
        
        Returns:
            str: JSON representation of configuration.
        """
        indent = 2 if pretty else None
        return json.dumps(self._config, indent=indent, default=str)
    
    def get_environment(self) -> str:
        """
        Get current environment name.
        
        Returns:
            str: Current environment (dev, prod, test).
        """
        return self._environment
    
    def get_config_path(self) -> Optional[Path]:
        """
        Get path to loaded configuration file.
        
        Returns:
            Path: Path to configuration file, or None if using defaults only.
        """
        return self._config_path
    
    def reload(self, config_path: Optional[str] = None) -> None:
        """
        Reload configuration from file or reset to defaults.
        
        Args:
            config_path (str, optional): New configuration file path.
                If None, resets to defaults.
        """
        logger.info(f"Reloading configuration from: {config_path or 'defaults'}")
        self._config = self._deep_copy(self._DEFAULTS)
        self._config_path = None
        
        if config_path:
            self._load_yaml(config_path)
        
        self._load_from_env()
        logger.info("Configuration reloaded successfully")
    
    # Helper methods
    
    @staticmethod
    def _deep_copy(obj: Any) -> Any:
        """Create a deep copy of nested dictionaries and lists."""
        if isinstance(obj, dict):
            return {k: ConfigManager._deep_copy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [ConfigManager._deep_copy(item) for item in obj]
        else:
            return obj
    
    @staticmethod
    def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deep merge override dictionary into base dictionary.
        
        Args:
            base (Dict): Base configuration dictionary.
            override (Dict): Override configuration dictionary.
        
        Returns:
            Dict: Merged configuration dictionary.
        """
        result = ConfigManager._deep_copy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = ConfigManager._deep_merge(result[key], value)
            else:
                result[key] = ConfigManager._deep_copy(value)
        
        return result
    
    def __repr__(self) -> str:
        """String representation of ConfigManager."""
        return (
            f"ConfigManager("
            f"environment={self._environment}, "
            f"config_path={self._config_path}, "
            f"keys={list(self._config.keys())}"
            f")"
        )


# Singleton instance for module-level access
_global_config: Optional[ConfigManager] = None


def init_config(
    config_path: Optional[str] = None,
    environment: str = "dev",
    required_keys: Optional[List[str]] = None
) -> ConfigManager:
    """
    Initialize and return singleton ConfigManager instance.
    
    Args:
        config_path (str, optional): Path to configuration file.
        environment (str): Environment type. Defaults to "dev".
        required_keys (List[str], optional): Required configuration keys.
    
    Returns:
        ConfigManager: Global configuration manager instance.
    """
    global _global_config
    _global_config = ConfigManager(config_path, environment, required_keys)
    return _global_config


def get_config() -> ConfigManager:
    """
    Get global ConfigManager instance.
    
    Returns:
        ConfigManager: Global configuration manager instance.
    
    Raises:
        ConfigError: If ConfigManager hasn't been initialized.
    """
    global _global_config
    if _global_config is None:
        raise ConfigError(
            "ConfigManager not initialized. Call init_config() first."
        )
    return _global_config
