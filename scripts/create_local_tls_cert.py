"""Create a short-lived self-signed certificate for local mobile camera testing."""

from __future__ import annotations

import argparse
import ipaddress
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", required=True, help="LAN IPv4 address used by the phone")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".streamlit/certs"),
    )
    args = parser.parse_args()
    address = ipaddress.ip_address(args.ip)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=30))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(address)]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    (args.output_dir / "localhost-key.pem").write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    (args.output_dir / "localhost-cert.pem").write_bytes(
        certificate.public_bytes(serialization.Encoding.PEM)
    )
    print(f"Created certificate for {args.ip} in {args.output_dir}")


if __name__ == "__main__":
    main()
