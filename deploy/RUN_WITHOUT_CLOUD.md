# Running VectorDrugMatch with no cloud account and no cost

Cloud Run staging (`DEPLOYMENT_READINESS.md`) needs a billing-enabled GCP project. That is **not required** for research use. The deployed
bundle is CPU-only and runs on an ordinary laptop. This file is the zero-cost path, verified on this machine on 2026-11-30.

## 1. Run the service locally (free, works today)
```bash
# one-time: build the image from the frozen bundle
bash deploy/build_image.sh outputs/final_audit_20261117/bundles/vdm-1.0.0

# run it (port 8010 here because 8000 may be taken by another project)
KEY=$(python -c "import secrets;print(secrets.token_urlsafe(32))"); echo "$KEY"
docker run -d --name vdm -p 127.0.0.1:8010:8000 -e VDM_API_KEY="$KEY" vectordrugmatch-api:vdm-1.0.0

curl -s localhost:8010/health
curl -s -X POST localhost:8010/rank -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
     -d '{"drug_id":"DB00945","top_k":20}'
```
Stop it with `docker stop vdm`; start it again with `docker start vdm`; remove it with `docker rm -f vdm`.

`-p 127.0.0.1:8010:8000` binds to localhost only, so nothing is reachable from the network. Verified behaviour: `/health` reports the
`FROZEN` bundle, a request without `X-API-Key` returns 401, and `/rank` returns ranked diseases with component scores, PrimeKG flags and
the disclaimer.

Without Docker: `pip install -r requirements-serving.lock`, then
`VDM_BUNDLE_DIR=outputs/final_audit_20261117/bundles/vdm-1.0.0 VDM_API_KEY=<secret> uvicorn src.serving.app:app --port 8010`.

## 2. Giving a collaborator access
Preferred: they clone the repository and run the service themselves. The bundle is reproducible from the committed protocol files and the
pinned notebooks; nothing has to be hosted.

If a reviewer needs to try your running instance, a temporary tunnel (`cloudflared tunnel --url http://localhost:8010`, free, no account)
exposes it for the length of the session. Keep `VDM_API_KEY` set, share the key out of band, and stop the tunnel afterwards. A tunnel makes
the service reachable from the internet, so treat it as a public deployment for as long as it runs.

## 3. Public hosting is NOT cleared yet - licence, not money
Free hosts (Hugging Face Spaces, Render free tier, Fly.io free allowance) would run the image at no cost, but publishing the bundle is a
**public release of PrimeKG-derived data**, and `Docs/LICENCE_AUDIT.md` still has unresolved rows:

* PrimeKG's aggregate is CC0, but constituent sources include DrugBank (CC BY-NC 4.0); whether CC0 overrides the constituent terms is
  recorded as **legally unresolved**.
* The bundle embeds drug and disease identifiers, names and training-derived reference data from that graph.
* DrugBank's academic-licence entitlement for this project is listed as yours to confirm.

Non-commercial research use on your own machine is consistent with the terms as recorded. Putting the bundle on a public endpoint is a
redistribution question that should be answered first. Resolve the NOT VERIFIED / PARTIAL / UNRESOLVED rows of `Docs/LICENCE_AUDIT.md`
(decisions H5-H7 in `Docs/HUMAN_ACTION_CHECKLIST.md`) before any public deployment.

## 4. What the free path does and does not give you
| | Local run | Cloud Run staging |
|---|---|---|
| Cost | none | billed GCP project |
| Scoring, explanations, auth, checksum verification | identical | identical |
| Reachable by others | no (localhost) | yes (private, IAM + key) |
| Always on | no | yes |
| Suitable for the research use in the model card | **yes** | yes |

Nothing in the research results depends on cloud deployment. The holdout evaluation, the comparisons and every number in the paper were
produced from the committed artifacts and free Colab GPU time.
