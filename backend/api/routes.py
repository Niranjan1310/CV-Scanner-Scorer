import asyncio
import logging
from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from backend.api.auth import get_current_user
from backend.models.schemas import (
    AnalysisResponse,
    ComponentScores,
    JDComparison,
    OptimizeRequest,
    OptimizeResponse,
    SkillValidationDetails,
)

logger = logging.getLogger('ats_resume_scorer')

router = APIRouter(prefix='/api/v1', tags=['Analysis'])


@router.post('/analyze-resume', response_model=AnalysisResponse)
async def analyze_resume(
    request: Request,
    resume: UploadFile = File(..., description='Resume file — PDF or DOCX, max 5 MB'),
    job_description: str = Form('', description='Job description text (optional)'),
    user_id: str = Depends(get_current_user),
):
    nlp      = request.app.state.nlp
    embedder = request.app.state.embedder


    try:
        file_bytes = await resume.read()
        filename   = resume.filename or 'resume'

        from backend.services.resume_parser import (
            FileParsingError,
            FileValidationError,
            parse_resume_file,
        )

        resume_text, _metadata = parse_resume_file(file_bytes, filename)
        logger.info(f"Parsed '{filename}': {len(resume_text)} chars extracted")

    except (FileParsingError, FileValidationError) as exc:
        logger.error(f'File parsing failed: {exc}')
        raise HTTPException(
            status_code=422,
            detail=f'Could not read or parse the resume: {exc}',
        )
    except Exception as exc:
        logger.error(f'Unexpected file parsing error: {exc}')
        raise HTTPException(
            status_code=422,
            detail=f'Could not read or parse the resume: {exc}',
        )

    #Full Analysis Pipeline 
    try:
        from backend.services.resume_analyzer import analyze_full_resume
        
        result = analyze_full_resume(
            resume_text=resume_text,
            nlp=nlp,
            embedder=embedder,
            job_description=job_description
        )
    except Exception as exc:
        logger.error(f'Full analysis pipeline failed: {exc}')
        raise HTTPException(status_code=500, detail=f'Analysis pipeline failed: {exc}')

    #Extract jd_comparison details
    jd_comparison_result = None
    if result.get('jd_comparison'):
        jd_comparison_result = JDComparison(
            match_percentage=round(float(result['jd_comparison'].get('match_percentage', 0.0)), 1),
            semantic_similarity=round(float(result['jd_comparison'].get('semantic_similarity', 0.0)), 3),
            matched_keywords=result['jd_comparison'].get('matched_keywords', [])[:20],
            missing_keywords=result['jd_comparison'].get('missing_keywords', [])[:15],
            skills_gap=result['jd_comparison'].get('skills_gap', [])[:10],
        )

    # Convert detailed_feedback objects from prediction into what schema expects
    detailed_fb = result.get('detailed_feedback', [])
    

    svd_raw = result.get('skill_validation_details') or {}
    skill_val_details = SkillValidationDetails(
        validated       = svd_raw.get('validated', []),
        unvalidated     = svd_raw.get('unvalidated', []),
        total           = svd_raw.get('total', 0),
        validated_count = svd_raw.get('validated_count', 0),
        validation_pct  = svd_raw.get('validation_pct', 0.0),
    )

    keyword_match_val = jd_comparison_result.match_percentage if jd_comparison_result else 0.0

    response = AnalysisResponse(
        ATS_score=result['ats_score'],
        component_scores=ComponentScores(**result['component_scores']),
        issues_summary=result['issues_summary'],
        detailed_feedback=detailed_fb,
        recommendations=result.get('recommendations', []),
        recommendation_summary=result.get('recommendation_summary', ''),
        estimated_improvement=result.get('estimated_improvement', 0.0),
        grammar_results=result.get('grammar_results'),
        location_results=result.get('location_results'),
        jd_match_analysis=jd_comparison_result,
        skill_validation_details=skill_val_details,

        # Retro-compatibility fields
        ats_score=result['ats_score'],
        keyword_match=keyword_match_val,
        missing_keywords=result.get('missing_keywords', []),
        matched_keywords=result.get('matched_keywords', []),
        suggestions=result.get('suggestions', []),
        strengths=result.get('strengths', []),
        critical_issues=result.get('critical_issues', []),
        skills=list(result.get('skills', [])[:20]),
        jd_comparison=jd_comparison_result,
        warnings=result.get('warnings', []),
        interpretation=result.get('interpretation', ''),
        parsed_resume=result.get('parsed_resume'),
        resume_text=result.get('resume_text'),
    )

    try:
        from backend.database.supabase_db import save_analysis
        db_payload = {k: v for k, v in result.items() if k != 'resume_text'}
        db_payload['keyword_match'] = keyword_match_val
        await save_analysis(user_id, filename, db_payload)
    except Exception as exc:
        logger.warning(f'History save failed (non-blocking): {exc}')

    return response


@router.post('/optimize-resume', response_model=OptimizeResponse)
async def optimize_resume(
    request: Request,
    payload: OptimizeRequest,
    user_id: str = Depends(get_current_user),
):
    """Run the cyclic multi-agent resume optimizer (Planner -> Rewriter <-> Critic -> Re-Scorer)."""
    nlp = request.app.state.nlp
    embedder = request.app.state.embedder

    history_insights: List[str] = []
    if user_id and user_id != '00000000-0000-0000-0000-000000000000':
        try:
            from backend.database.supabase_db import get_user_history
            past = await get_user_history(user_id)
            if past:
                scores = [float(item.get('ats_score', 0)) for item in past[:5]]
                missing_counts: dict[str, int] = {}
                for item in past[:5]:
                    for kw in item.get('missing_keywords', [])[:10]:
                        missing_counts[kw] = missing_counts.get(kw, 0) + 1
                recurring = [k for k, cnt in sorted(missing_counts.items(), key=lambda x: -x[1]) if cnt >= 2][:5]
                history_insights.append(f"Recent ATS scores across {len(scores)} past upload(s): {scores}")
                if recurring:
                    history_insights.append(f"Recurring missing JD keywords: {', '.join(recurring)}")
        except Exception as exc:
            logger.warning(f'History lookup skipped during optimization: {exc}')

    try:
        from backend.agents.optimizer_graph import run_resume_optimization
        opt_result = await asyncio.to_thread(
            run_resume_optimization,
            resume_text=payload.resume_text,
            parsed_resume=payload.parsed_resume,
            embedder=embedder,
            nlp=nlp,
            job_description=payload.job_description,
            user_clarifications=payload.user_clarifications,
            target_score=payload.target_score,
            max_iterations=payload.max_iterations,
            user_id=user_id,
            history_insights_loader=lambda _uid: history_insights,
        )
        return OptimizeResponse(**opt_result)
    except Exception as exc:
        logger.error(f'Agentic resume optimization failed: {exc}')
        raise HTTPException(status_code=500, detail=f'Optimization pipeline failed: {exc}')

@router.get('/health')
async def health_check(request: Request):
    """Health check — confirms models are loaded and the API is ready."""
    return {
        'status':          'healthy',
        'nlp_loaded':      request.app.state.nlp is not None,
        'embedder_loaded': request.app.state.embedder is not None,
    }

@router.get('/history')
async def get_history(user_id: str = Depends(get_current_user)):
    """Return the signed-in user's past analyses (identity comes from the JWT)."""
    from backend.database.supabase_db import get_user_history
    try:
        return await get_user_history(user_id)
    except Exception as exc:
        logger.error(f'History fetch failed: {exc}')
        raise HTTPException(status_code=500, detail=f'Could not load history: {exc}')


@router.delete('/history/{analysis_id}')
async def delete_history_entry(
    analysis_id: str,
    user_id: str = Depends(get_current_user),
):
    """Delete one analysis from the signed-in user's history."""
    from backend.database.supabase_db import delete_analysis
    try:
        success = await delete_analysis(analysis_id, user_id)
        if not success:
            raise HTTPException(status_code=404, detail='Analysis not found or not owned by this user.')
        return {'status': 'deleted', 'id': analysis_id}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f'History delete failed: {exc}')
        raise HTTPException(status_code=500, detail=f'Could not delete: {exc}')
    

@router.post('/generate-pdf')
async def generate_pdf(
    data: AnalysisResponse,
    user_id: str = Depends(get_current_user),
):
    from backend.services.report_generator import generate_html_reports
    from backend.services.pdf_export import generate_combined_pdf
    from fastapi.responses import Response

    try:
        html_docs = generate_html_reports(data.model_dump())
        pdf_bytes = generate_combined_pdf(html_docs)

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": "attachment; filename=ats_report.pdf"
            }
        )
    except Exception as e:
        logger.error(f'Failed to generate PDF: {e}')
        raise HTTPException(status_code=500, detail=f"Failed to generate PDF: {e}")
    

@router.get('/history/{analysis_id}/pdf')
async def generate_history_pdf(
    analysis_id: str,
    user_id: str = Depends(get_current_user),
):
    from backend.database.supabase_db import get_user_history
    from backend.services.report_generator import generate_html_reports
    from backend.services.pdf_export import generate_combined_pdf
    from fastapi.responses import Response

    history = await get_user_history(user_id)
    analysis_data = next((item["analysis_result"] for item in history if item["id"] == analysis_id), None)

    if not analysis_data:
        raise HTTPException(status_code=404, detail="Analysis not found")

    try:
        html_docs = generate_html_reports(analysis_data)
        pdf_bytes = generate_combined_pdf(html_docs)

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=ats_report_{analysis_id}.pdf"
            }
        )
    except Exception as e:
        logger.error(f'Failed to generate PDF for history: {e}')
        raise HTTPException(status_code=500, detail=f"Failed to generate PDF: {e}")