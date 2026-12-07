# Registration replacement: readiness audit

The existing longitudinal contour study is preserved. No replacement registration result is reported by this file or by Step 51.

The proposed published implementation is [QTIM-Lab EyeLiner](https://github.com/QTIM-Lab/EyeLiner), described by [Veturi et al., Ophthalmology Science](https://doi.org/10.1016/j.xops.2024.100664). The source revision for the readiness audit is `4b5e86c93faf0f85710a7de2d1928a3c50f10958`. The documented anatomical pipeline requires vessel preprocessing; supplied GRAPE disc/cup contours and FIRE field-of-view masks are not vessel segmentations. A published method's previous validation does not validate its transfer to these images or calibrate our contour uncertainty.

Download `51_audit_registration_replacement.py` into the existing project folder and run:

```powershell
Set-Location -LiteralPath 'E:\Sadia Project' -ErrorAction Stop
python '.\51_audit_registration_replacement.py' --fetch-upstream
```

The optional flag downloads only the pinned official source into a new subfolder. The audit installs no packages, fits no registration model and reads no visit-4 outcomes. It verifies all 80 candidate GRAPE pairs, including earlier failures/reviews, decodes/fingerprints the original photographs, checks for official-layout FIRE inputs, and records the installed runtime. Reports, input manifests and a technical evaluation plan use the `51_registration_replacement_` prefix beside the script. Existing results and manuscripts are preserved.

Share the text report before choosing the isolated EyeLiner/segmentation runtime. The original forecasting environment should not be downgraded to meet an older upstream dependency specification. The next experimental decision depends on the actual available masks, official images, source and environment.

The complete official [FIRE dataset](https://projects.ics.forth.gr/cvrl/fire/) is distinct from the earlier 28-pair GPOreg subset. Input layout/count checks alone do not establish original-archive byte provenance. Manual reference coordinates must remain separate from transform fitting. Shared-image dependence, explicit failures, native-coordinate errors, uncertainty coverage and preservation of injected structural changes require assessment before new contour maps support scientific claims.
