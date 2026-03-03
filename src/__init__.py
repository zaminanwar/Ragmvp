import os

# Fix SSL issues with corporate proxy certs (Zscaler etc.)
# All connections are to localhost Ollama, so SSL verification is not needed.
os.environ.pop("SSL_CERT_FILE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)
