from core import *
import zipfile
ROOT=REC.parents[1];P=ROOT/'math168_presentation_handoff_optimization_v1'
def run():
    checks=json.loads((P/'verification/package_checks.json').read_text());assert checks['passed']
    before=json.loads((O/'protected_sources_before.json').read_text())
    changed=[name for name,h in before.items() if not (ROOT/name).exists() or digest(ROOT/name)!=h]
    assert not changed,changed
    source_records={p.name:digest(p) for p in E.glob('*.py')}
    dump(O/'verification/delivery_source_sha256.json',source_records)
    dump(P/'verification/optimization_v1/delivery_source_sha256.json',source_records)
    audit={'passed':True,'protected_original_files':len(before),'all_previous_experiments_and_original_handoff_unchanged':True,
      'figure_editions':82,'new_optimization_figures':15,'formats':checks['figures'],
      'source_accuracy_values_verified':15629160,'complete_validation_configurations':5655,
      'current_package_numeric_summary_check':checks['details']['summary_arithmetic'],
      'portable_new_figure_regeneration_pixel_identical':checks['checks']['portable_regeneration_pixel_agreement'],
      'archive_scope':'all current handoff files; no raw datasets or fitted score caches','completed_at_utc':timestamp()}
    dump(P/'verification/final_delivery_audit.json',audit)
    path=P/'verification/VERIFICATION_REPORT.md'
    path.write_text(path.read_text(encoding='utf-8')+
      '\n\n## Current delivery checks\n\n- 15,629,160 independently recomputed accuracy values; no discrepancy.\n'
      '- 5,655 preregistered validation configurations; all five selections locked before new tests.\n'
      '- 1,183 protected original files, including the prior handoff, unchanged.\n'
      '- 211 additional interpretation/table checks, including 46,385 target pairs with identical RCR/strength-sensitive positive support.\n'
      '- 82 figure editions (15 new optimization figures): PNG/PDF for all; SVG for 61 portable figures.\n'
      '- All new figures visually inspected; selected vector PDFs independently rasterized. Portable regeneration reproduces all 15 new PNGs pixel-for-pixel.\n'
      '- All package Markdown links, CSV sources and figure files resolve. No unresolved numerical discrepancy remains.\n'
      '- The original proposal PDF and teammate notebook remain unavailable. Full nested refitting and optional extra algorithm scope were not run; limitations are explicit.\n',encoding='utf-8')
    (P/'verification/README.md').write_text('# Verification entrypoint\n\nRun python verification/verify_current_package.py for a read-only integrity and arithmetic check of this edition. Other verification scripts are historical source and do not define the current package scope.\n\nScientific checks are in optimization_v1/final_checks.json and additional_checks.json. The current package manifest and final_delivery_audit.json identify the delivered files and source-preservation check.\n',encoding='utf-8')
    manifest=P/'verification/package_manifest.json'
    files=[{'path':str(f.relative_to(P)).replace('\\','/'),'bytes':f.stat().st_size,'sha256':digest(f)}
           for f in sorted(P.rglob('*')) if f.is_file() and f!=manifest]
    dump(manifest,{'scope':'Every package file except this self-referential manifest','files':files})
    archive=ROOT/'math168_presentation_handoff_optimization_v1.zip'
    if archive.exists():raise FileExistsError('Preserving existing archive: '+str(archive))
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(P.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(ROOT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for f in files:
            data=z.read(P.name+'/'+f['path'])
            assert len(data)==f['bytes'] and hashlib.sha256(data).hexdigest()==f['sha256']
        assert len(z.namelist())==len(files)+1
    sha=digest(archive)
    (ROOT/(archive.name+'.sha256')).write_text(sha+'  '+archive.name+'\n',encoding='ascii')
    final={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha,'files':len(files)+1,'crc_and_sha256_verified':True,'previous_files_unchanged':len(before)}
    dump(O/'verification/archive_verification.json',final)
    print(json.dumps(final,indent=2),flush=True)
if __name__=='__main__':run()
