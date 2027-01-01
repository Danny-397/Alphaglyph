# Security policy

## Reporting a problem

Please don't describe a security problem in a public issue. Use the
[private report form](https://github.com/Danny-397/Alphaglyph/security/advisories/new) instead. Only
the maintainer can see what you send.

If GitHub doesn't show you that form, [open an issue](https://github.com/Danny-397/Alphaglyph/issues/new)
that only asks for a private way to get in touch, and leave out the details.

Please include what the problem is, how to reproduce it, which page or API address is affected, and what someone
could do with it.

AlphaGlyph is run by one person, so a reply can take a few days. Please allow time for a fix
before you publish anything. You'll be credited if you'd like to be.

## What's covered

The code in this repository, [alphaglyph.org](https://alphaglyph.org) and its API. There are no
accounts, so the reports that matter most are ways to:

- get at the server's API keys
- make the server run code, or fetch addresses it shouldn't
- run code in someone else's browser
- take the API down with a single request

Fixes go into the latest version on `main`. Older versions don't get separate fixes.

## What isn't

- A backtest or statistic that looks wrong. That's a bug, so please open a normal issue.
- Problems in Render, Vercel or the price data providers themselves. Please tell them.

## Testing safely

Please don't flood the site with requests, because it runs on a small server.
