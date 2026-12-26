# Contributing

Bug reports, fixes and measurements against real people are welcome. For a larger change, open an issue first so that we can agree on the direction.

## Set up

You need Node 20 or newer.

```bash
git clone https://github.com/alhoo/human-body.git
cd human-body
npm install
npm run serve
```

Then open <http://127.0.0.1:8833/site/> or one of the demos listed in the [README](README.md).

| Command | What it does |
| --- | --- |
| `npm test` | Every test suite; a few minutes |
| `node --test test/gait.test.mjs` | One suite |
| `npm run bake` | Simulates the dance for `demo/dance/`; about 600 MB, a quarter of an hour or more |
| `npm run site` | Builds the public website into `out/www/` |
| `node tools/upload-site.mjs s3://bucket/folder` | Uploads `out/www/` compressed; `--dry` only shows what it would do |

## Making a change

1. Branch from `main`.
2. Add or extend a test that fails without your change.
3. Run `npm test`. If a limit in a test no longer holds, fix the cause. Do not loosen the limit unless you can show that it was wrong, and say so in the pull request.
4. Look at the result in the demo that shows it. Many faults in a body pass every number and are still obvious to the eye.
5. Open a pull request that says what changed, why, and how you checked it. Add a picture when something looks different.

Keep to the style of the file you are in: ES modules, no build step, no runtime dependency other than three.js. `model/` and the baked files are generated; change the tool that writes them ([tools/](tools/README.md)), not the output.

## Data and assets

For any new data, recording, model, image or sound, name its source and license in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) in the same pull request. Material without a license that allows redistribution cannot be accepted. That includes AIST++.

## Scope

The model covers adults from 18 to 90, and changes that add children are not accepted. Nothing here is meant for diagnosis.

## License

By contributing you agree that your work is licensed under the [Apache License 2.0](LICENSE).
