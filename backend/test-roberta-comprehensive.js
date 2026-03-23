#!/usr/bin/env node
// tests roberta on all pairs in the dataset to find weird/wrong predictions

const axios = require('axios');
const fs = require('fs');
const csv = require('csv-parser');

const API_URL = 'http://localhost:5002/api';
const ROBERTA_URL = 'http://localhost:5001';

// storing all results here
const testResults = {
  totalPairs: 0,
  tested: 0,
  matches: 0,
  nonMatches: 0,
  errors: 0,
  suspiciousCases: [],
  edgeCases: [],
  statistics: {
    exactCompanyMatchDifferentSymbol: [],
    similarCompanyDifferentSymbol: [],
    sameSymbol: [],
    highConfidenceMatches: [],
    lowConfidenceMatches: [],
    borderlineCases: []
  }
};

// grab all records from the server
async function loadRecords() {
  try {
    const response = await axios.get(`${API_URL}/records`, {
      params: { limit: 10000 }
    });
    return response.data.records;
  } catch (error) {
    console.error('Error loading records:', error.message);
    throw error;
  }
}

// make sure roberta is actually running before we start
async function checkRobertaService() {
  try {
    const response = await axios.get(`${ROBERTA_URL}/health`);
    console.log('RoBERTa service is running');
    console.log('  Device:', response.data.device);
    console.log('  Model loaded:', response.data.model_loaded);
    return true;
  } catch (error) {
    console.error('RoBERTa service is not running!');
    console.error('  Please start it with: cd roberta-service && python roberta_server.py');
    return false;
  }
}

// send two records to the api for comparison
async function compareRecords(record1, record2) {
  try {
    const response = await axios.post(`${API_URL}/compare`, {
      record1Id: record1._id,
      record2Id: record2._id,
      model: 'roberta'
    });
    return response.data;
  } catch (error) {
    return { error: error.message };
  }
}

// check if a result looks wrong or suspicious
function analyzeResult(record1, record2, result) {
  const r1 = record1;
  const r2 = record2;
  const res = result.result;

  // pull out the important bits
  const companyExactMatch = r1.companyName?.trim().toLowerCase() === r2.companyName?.trim().toLowerCase();
  const symbolMatch = r1.symbol === r2.symbol;
  const companySimilar = jaccardSimilarity(
    extractWords(r1.companyName || ''),
    extractWords(r2.companyName || '')
  ) > 0.5;

  const caseInfo = {
    record1: {
      company: r1.companyName,
      security: r1.securityName,
      symbol: r1.symbol
    },
    record2: {
      company: r2.companyName,
      security: r2.securityName,
      symbol: r2.symbol
    },
    result: {
      prediction: res.prediction,
      probability: res.probability,
      confidence: res.confidence,
      isMatch: res.isMatch
    },
    flags: {
      companyExactMatch,
      symbolMatch,
      companySimilar
    }
  };

  // same company different symbol - should definitely match
  if (companyExactMatch && !symbolMatch) {
    testResults.statistics.exactCompanyMatchDifferentSymbol.push(caseInfo);

    // this is bad - same company but model said no match??
    if (!res.isMatch) {
      testResults.suspiciousCases.push({
        ...caseInfo,
        issue: 'POTENTIAL FALSE NEGATIVE: Exact company match but not matched',
        severity: 'HIGH'
      });
    }
  }

  // similar names but different companies - need to be careful here
  if (!companyExactMatch && companySimilar && !symbolMatch) {
    testResults.statistics.similarCompanyDifferentSymbol.push(caseInfo);

    // sketchy - matched similar companies but wasn't even confident about it
    if (res.isMatch && res.probability < 0.7) {
      testResults.suspiciousCases.push({
        ...caseInfo,
        issue: 'POTENTIAL FALSE POSITIVE: Similar companies matched with low confidence',
        severity: 'MEDIUM'
      });
    }
  }

  // same symbol - this should 100% be a match
  if (symbolMatch && r1.symbol && r1.symbol.trim() !== '') {
    testResults.statistics.sameSymbol.push(caseInfo);

    // really bad - same ticker symbol but model says no match
    if (!res.isMatch) {
      testResults.suspiciousCases.push({
        ...caseInfo,
        issue: 'CRITICAL: Same symbol but not matched',
        severity: 'CRITICAL'
      });
    }
  }

  // high confidence ones
  if (res.probability > 0.9) {
    testResults.statistics.highConfidenceMatches.push(caseInfo);
  }

  // model is basically guessing on these
  if (res.probability > 0.4 && res.probability < 0.6) {
    testResults.statistics.lowConfidenceMatches.push(caseInfo);
  }

  // borderline cases where the rules kicked in and changed the prediction
  if (res.modelInfo?.note) {
    testResults.statistics.borderlineCases.push({
      ...caseInfo,
      note: res.modelInfo.note
    });
  }
}

// pull words out of a string
function extractWords(text) {
  if (!text) return [];
  const words = text.toLowerCase().match(/\b[a-z0-9]+\b/g) || [];
  return [...new Set(words)];
}

// jaccard similarity between two word sets
function jaccardSimilarity(set1, set2) {
  const s1 = new Set(set1);
  const s2 = new Set(set2);
  const union = new Set([...s1, ...s2]);
  if (union.size === 0) return 0;
  const intersection = new Set([...s1].filter(x => s2.has(x)));
  return intersection.size / union.size;
}

// main test loop - goes through all pairs
async function runComprehensiveTest(sampleSize = null) {
  console.log('\n' + '='.repeat(70));
  console.log('COMPREHENSIVE ROBERTA MODEL TESTING');
  console.log('='.repeat(70) + '\n');

  // check if roberta is up
  const serviceReady = await checkRobertaService();
  if (!serviceReady) {
    process.exit(1);
  }

  console.log('\nLoading records...');
  const records = await loadRecords();
  console.log(`Loaded ${records.length} records\n`);

  if (records.length === 0) {
    console.log('No records found. Please upload a CSV file first.');
    process.exit(1);
  }

  // figure out how many records to test
  let testRecords = records;
  if (sampleSize && sampleSize < records.length) {
    // just grab a random subset
    testRecords = records.sort(() => 0.5 - Math.random()).slice(0, sampleSize);
    console.log(`Testing random sample of ${sampleSize} records`);
  } else {
    console.log(`Testing all ${records.length} records`);
  }

  // n choose 2 pairs
  testResults.totalPairs = (testRecords.length * (testRecords.length - 1)) / 2;
  console.log(`Total pairs to test: ${testResults.totalPairs.toLocaleString()}\n`);

  // progress bar stuff
  const progressBarWidth = 50;
  let lastProgress = 0;

  console.log('Testing pairs...\n');

  // loop through every pair
  for (let i = 0; i < testRecords.length; i++) {
    for (let j = i + 1; j < testRecords.length; j++) {
      const record1 = testRecords[i];
      const record2 = testRecords[j];

      // run the comparison
      const result = await compareRecords(record1, record2);

      testResults.tested++;

      if (result.error) {
        testResults.errors++;
      } else {
        if (result.result.isMatch) {
          testResults.matches++;
        } else {
          testResults.nonMatches++;
        }

        // see if anything looks off
        analyzeResult(record1, record2, result);
      }

      // update the progress bar
      const progress = Math.floor((testResults.tested / testResults.totalPairs) * 100);
      if (progress !== lastProgress) {
        const filled = Math.floor((progress / 100) * progressBarWidth);
        const empty = progressBarWidth - filled;
        const bar = '#'.repeat(filled) + '-'.repeat(empty);
        process.stdout.write(`\r[${bar}] ${progress}% (${testResults.tested.toLocaleString()}/${testResults.totalPairs.toLocaleString()})`);
        lastProgress = progress;
      }
    }
  }

  console.log('\n\n' + '='.repeat(70));
  console.log('TEST RESULTS');
  console.log('='.repeat(70) + '\n');

  // print summary
  console.log('SUMMARY:');
  console.log(`  Total pairs tested: ${testResults.tested.toLocaleString()}`);
  console.log(`  Matches: ${testResults.matches.toLocaleString()} (${((testResults.matches / testResults.tested) * 100).toFixed(2)}%)`);
  console.log(`  Non-matches: ${testResults.nonMatches.toLocaleString()} (${((testResults.nonMatches / testResults.tested) * 100).toFixed(2)}%)`);
  console.log(`  Errors: ${testResults.errors}`);
  console.log();

  // breakdown by category
  console.log('CATEGORIES:');
  console.log(`  Exact company, different symbol: ${testResults.statistics.exactCompanyMatchDifferentSymbol.length}`);
  console.log(`  Similar company, different symbol: ${testResults.statistics.similarCompanyDifferentSymbol.length}`);
  console.log(`  Same symbol: ${testResults.statistics.sameSymbol.length}`);
  console.log(`  High confidence (>90%): ${testResults.statistics.highConfidenceMatches.length}`);
  console.log(`  Low confidence (40-60%): ${testResults.statistics.lowConfidenceMatches.length}`);
  console.log(`  Borderline cases (rule applied): ${testResults.statistics.borderlineCases.length}`);
  console.log();

  // the ones that look wrong
  console.log(`SUSPICIOUS CASES: ${testResults.suspiciousCases.length}\n`);

  if (testResults.suspiciousCases.length > 0) {
    console.log('Top 20 suspicious cases:\n');
    testResults.suspiciousCases.slice(0, 20).forEach((sc, idx) => {
      console.log(`${idx + 1}. [${sc.severity}] ${sc.issue}`);
      console.log(`   Record 1: "${sc.record1.company}" (${sc.record1.symbol})`);
      console.log(`   Record 2: "${sc.record2.company}" (${sc.record2.symbol})`);
      console.log(`   Prediction: ${sc.result.prediction} (${(sc.result.probability * 100).toFixed(1)}% confidence)`);
      console.log();
    });
  }

  // dump results to json
  const reportPath = '/Users/mihirbhupathiraju/FYP-ER/roberta-test-report.json';
  fs.writeFileSync(reportPath, JSON.stringify(testResults, null, 2));
  console.log(`\nDetailed report saved to: ${reportPath}`);

  // also make a nice markdown report
  generateHumanReadableReport();
}

// writes out a markdown version of the report
function generateHumanReadableReport() {
  const reportPath = '/Users/mihirbhupathiraju/FYP-ER/ROBERTA_TEST_REPORT.md';

  let report = `# RoBERTa Model Comprehensive Test Report\n\n`;
  report += `Generated: ${new Date().toISOString()}\n\n`;

  report += `## Summary\n\n`;
  report += `- **Total Pairs Tested**: ${testResults.tested.toLocaleString()}\n`;
  report += `- **Matches**: ${testResults.matches.toLocaleString()} (${((testResults.matches / testResults.tested) * 100).toFixed(2)}%)\n`;
  report += `- **Non-matches**: ${testResults.nonMatches.toLocaleString()} (${((testResults.nonMatches / testResults.tested) * 100).toFixed(2)}%)\n`;
  report += `- **Errors**: ${testResults.errors}\n\n`;

  report += `## Category Breakdown\n\n`;
  report += `| Category | Count |\n`;
  report += `|----------|-------|\n`;
  report += `| Exact company, different symbol | ${testResults.statistics.exactCompanyMatchDifferentSymbol.length} |\n`;
  report += `| Similar company, different symbol | ${testResults.statistics.similarCompanyDifferentSymbol.length} |\n`;
  report += `| Same symbol | ${testResults.statistics.sameSymbol.length} |\n`;
  report += `| High confidence (>90%) | ${testResults.statistics.highConfidenceMatches.length} |\n`;
  report += `| Low confidence (40-60%) | ${testResults.statistics.lowConfidenceMatches.length} |\n`;
  report += `| Borderline cases (rule applied) | ${testResults.statistics.borderlineCases.length} |\n\n`;

  report += `## Suspicious Cases (${testResults.suspiciousCases.length})\n\n`;

  if (testResults.suspiciousCases.length > 0) {
    testResults.suspiciousCases.forEach((sc, idx) => {
      report += `### ${idx + 1}. [${sc.severity}] ${sc.issue}\n\n`;
      report += `**Record 1:**\n`;
      report += `- Company: ${sc.record1.company}\n`;
      report += `- Security: ${sc.record1.security}\n`;
      report += `- Symbol: ${sc.record1.symbol}\n\n`;
      report += `**Record 2:**\n`;
      report += `- Company: ${sc.record2.company}\n`;
      report += `- Security: ${sc.record2.security}\n`;
      report += `- Symbol: ${sc.record2.symbol}\n\n`;
      report += `**Result:** ${sc.result.prediction} (${(sc.result.probability * 100).toFixed(1)}% confidence)\n\n`;
      report += `---\n\n`;
    });
  } else {
    report += `No suspicious cases found!\n\n`;
  }

  // show some examples of same company different symbols
  if (testResults.statistics.exactCompanyMatchDifferentSymbol.length > 0) {
    report += `## Sample: Exact Company Match, Different Symbols\n\n`;
    testResults.statistics.exactCompanyMatchDifferentSymbol.slice(0, 10).forEach((sc, idx) => {
      report += `${idx + 1}. **${sc.record1.company}**\n`;
      report += `   - Symbol 1: ${sc.record1.symbol} (${sc.record1.security})\n`;
      report += `   - Symbol 2: ${sc.record2.symbol} (${sc.record2.security})\n`;
      report += `   - Result: ${sc.result.prediction} (${(sc.result.probability * 100).toFixed(1)}%)\n\n`;
    });
  }

  fs.writeFileSync(reportPath, report);
  console.log(`Human-readable report saved to: ${reportPath}\n`);
}

// parse cli args - can pass a sample size
const args = process.argv.slice(2);
let sampleSize = null;

if (args.length > 0) {
  const size = parseInt(args[0]);
  if (!isNaN(size) && size > 0) {
    sampleSize = size;
  }
}

// kick it off
runComprehensiveTest(sampleSize).catch(error => {
  console.error('\nError running test:', error);
  process.exit(1);
});
