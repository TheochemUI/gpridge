# Security Policy for GPRidge

## Supported Versions

We support and maintain the following versions of GPRidge:
- `1.2.x` (Latest stable version)
- `1.1.x` (Previous stable version)


## Reporting a Vulnerability

We take the security of our software seriously. If you find a security vulnerability in GPRidge, notify us promptly. You can report security vulnerabilities through GitHub Security Advisories or by contacting the maintainer directly at [rgoswami@ieee.org](mailto:rgoswami@ieee.org).


## Response Timelines

We aim to respond to security reports within 48 hours. The time required to resolve and release a fix will depend on the severity of the vulnerability and the complexity of the required changes. We will provide regular updates to reporters on the progress of fixing the vulnerability.


## Supply-Chain Verification Posture

To ensure the integrity and security of our software supply chain, we employ the following measures:
- **SHA-pinned GitHub Actions**: All GitHub Actions used in our workflows are pinned to specific SHA values to prevent the use of compromised or tampered actions.
- **CycloneDX SBOM**: We generate a CycloneDX Software Bill of Materials (SBOM) for our releases to provide transparency about the components used in our software.
- **C ABI Symbol Check**: We run a C ABI symbol check to verify that the exported symbols in our libraries are consistent and do not introduce breaking changes.
- **Optional rgsafemath IEEE-754 FP-contraction Guard**: We provide an optional guard to prevent floating-point contraction, ensuring consistent and predictable floating-point behavior.


## Disclaimer

This policy outlines our approach to handling security vulnerabilities. However, no software can be guaranteed to be 100% secure. Users should follow standard security practices for securing their systems and report any suspected vulnerabilities promptly.
