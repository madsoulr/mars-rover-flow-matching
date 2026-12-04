# Raw HiRISE products (Spirit / Gusev Crater)

Do not modify files in this directory. Download from the HiRISE PDS archive:

```bash
BASE=https://hirise-pds.lpl.arizona.edu/PDS/DTM/PSP/ORB_001500_001599/PSP_001513_1655_PSP_001777_1650

curl -L -O "$BASE/DTEEC_001513_1655_001777_1650_U01.IMG"
curl -L -O "$BASE/PSP_001777_1650_RED_A_01_ORTHO.JP2"
curl -L -O "$BASE/PSP_001777_1650_RED_A_01_ORTHO.LBL"
```

Expected products:

- `DTEEC_001513_1655_001777_1650_U01.IMG` (~270 MB)
- `PSP_001777_1650_RED_A_01_ORTHO.JP2` (~320 MB)
- `PSP_001777_1650_RED_A_01_ORTHO.LBL` (detached PDS label)
