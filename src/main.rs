use std::{collections::HashSet, vec};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct MinerResponse
{
    uid: u16,
    input: u128,
    output: Option<u128>,
    baseline_score: u8,
}

#[derive(Deserialize)]
pub struct ReplayFixture {
    cases: Vec<ReplayCase>,
}

#[derive(Deserialize)]
pub struct ReplayCase {
    name: String,
    #[allow(dead_code)]
    previous_scores: Vec<f64>,
    records: Vec<MinerResponse>,
    #[allow(dead_code)]
    next_scores: Vec<f64>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Evaluation
{
    uid: u16,
    expected_score: u8,
    actual_score: u8,
}

fn load_responses(path: &str) -> Result<ReplayFixture, String>
{
    let str = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let fixture: ReplayFixture = serde_json::from_str(str.as_str()).map_err(|e| e.to_string())?;
    validate_fixture(&fixture)?;
    Ok(fixture)
}

fn validate_fixture(fixture: &ReplayFixture) -> Result<(), String>
{
    if fixture.cases.is_empty()
    {
        return Err("Empty Fixture".to_string());
    }
    Ok(())
}

fn evaluate(response: &MinerResponse) -> Evaluation
{
    if response.input.checked_mul(2) != None && response.output == response.input.checked_mul(2)
    {
        return Evaluation { uid: response.uid, expected_score: response.baseline_score, actual_score: 1 }
    }
    Evaluation { uid: response.uid, expected_score: response.baseline_score, actual_score: 0 }
}

fn detect_regressions(
    evaluations: &[Evaluation]
) -> Vec<&Evaluation>
{
    evaluations.iter()
    .filter(|elem|  elem.expected_score != elem.actual_score)
    .collect()
}

fn evaluate_batch(
    responses: &[MinerResponse]
) -> Result<Vec<Evaluation>, String>
{
    let mut eval_result : Vec<Evaluation> = vec![];
    let mut dup_uids: HashSet<u16> = HashSet::new();
    if responses.is_empty()
    {
        return Err("Empty Batch".to_string());
    }
    for elem in responses
    {
        if dup_uids.insert(elem.uid) == false
        {
            return Err("Duplicate uids".to_string())
        }
        eval_result.push(evaluate(elem));
    }
    Ok(eval_result)
}

fn main() -> Result<(), String>
{
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2
    {
        eprintln!("Wrong arguments number");
        std::process::exit(1);
    }

    let fixture = load_responses(&args[1])?;
    let mut total_evaluations = 0;
    let mut total_regressions = 0;

    println!("=== TensorReplay ===");
    for case in &fixture.cases {
        let evaluations = evaluate_batch(&case.records)?;
        let regressions = detect_regressions(&evaluations);
        total_evaluations += evaluations.len();
        total_regressions += regressions.len();

        println!("\n[CASE] {}", case.name);
        println!("Evaluated miners: {}", evaluations.len());
        println!("Regressions: {}", regressions.len());
        for regression in &regressions {
            println!(
                "Regression: uid={} expected_score={} actual_score={}",
                regression.uid, regression.expected_score, regression.actual_score
            );
        }
    }

    println!("\n=== Summary ===");
    println!("Cases: {}", fixture.cases.len());
    println!("Evaluations: {}", total_evaluations);
    println!("Regressions: {}", total_regressions);

    if total_regressions > 0
    {
        std::process::exit(1);
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_correct_answer() {
        let corr_ans = vec![
            MinerResponse{
                uid:1,
                input:100,
                output:Some(200),
                baseline_score:1
            }
        ];
        let corr_detec = evaluate_batch(&corr_ans).unwrap();
        let corr_eval = detect_regressions(&corr_detec);
        if !corr_eval.is_empty()
        {
            panic!("Incorrect answers");
        }
    }

    #[test]
    fn test_incorrect_answer() {
        let incorr_ans = vec![
            MinerResponse{
                uid:1,
                input:0,
                output:Some(100),
                baseline_score:1
            }
        ];
        let incorr_detec = evaluate_batch(&incorr_ans).unwrap();
        assert_eq!(incorr_detec[0].actual_score, 0);
    }

    #[test]
    fn test_empty_batch() {
        let incorr_ans = vec![];
        let res = evaluate_batch(&incorr_ans);
        assert_eq!(res.err(), Some("Empty Batch".to_string()));
    }

    #[test]
    fn test_empty_fixture() {
        let fixture = ReplayFixture { cases: vec![] };
        assert_eq!(
            validate_fixture(&fixture),
            Err("Empty Fixture".to_string())
        );
    }

    #[test]
    fn test_duplicate_uids() {
        let incorr_ans = vec![
            MinerResponse{
                uid:1,
                input:0,
                output:Some(100),
                baseline_score:1
            } ,
            MinerResponse{
                uid:1,
                input:0,
                output:Some(100),
                baseline_score:1
            }
        ];
        let res = evaluate_batch(&incorr_ans);
        assert_eq!(res.err(), Some("Duplicate uids".to_string()));
    }

    #[test]
    fn test_regression_detected() {
        let corr_ans = vec![
            MinerResponse{
                uid:1,
                input:100,
                output:Some(200),
                baseline_score:0
            }
        ];
        let corr_detec = evaluate_batch(&corr_ans).unwrap();
        let corr_eval = detect_regressions(&corr_detec);
        assert_eq!(corr_eval, vec![&Evaluation{uid:1,expected_score:0,actual_score:1}]);
    }

    #[test]
    fn test_no_regression() {
        let corr_ans = vec![
            MinerResponse {
                uid: 1,
                input: 42,
                output: Some(50),
                baseline_score: 0,
            }
        ];
        let corr_detec = evaluate_batch(&corr_ans).unwrap();
        let corr_eval = detect_regressions(&corr_detec);
        if !corr_eval.is_empty()
        {
            panic!("Incorrect answers");
        }
        // assert_eq!(corr_eval, vec![]);
    }

    #[test]
    fn test_missing_output() {
        let response = MinerResponse {
            uid: 1,
            input: 42,
            output: None,
            baseline_score: 1,
        };
        assert_eq!(evaluate(&response).actual_score, 0);
    }

    #[test]
    fn test_overflow() {
        let response = MinerResponse {
            uid: 1,
            input: u128::MAX,
            output: None,
            baseline_score: 1,
        };
        assert_eq!(evaluate(&response).actual_score, 0);
    }
}