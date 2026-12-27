# Security

Found a hole? Please [report it privately](https://github.com/IustinPoleac/FaastF1/security/advisories/new) instead of
opening an issue. I aim to answer within a week.

What to know about the parts:

- **Website:** static files. No accounts, no cookies, no forms, no visitor data. A content security policy in every page
  only allows scripts that were part of the build.
- **Dashboard and API:** meant for your own computer. They have no login, so `compose.yaml` only opens them to that
  computer. Do not put them on the internet without a login in front.
- **Models:** saved as JSON, not pickle, because loading a pickle file can run code.

Every push and every Monday, `security.yml` checks all packages against known holes and scans the code. Two holes
without a fixed version are listed there with the reason why they cannot be reached.
