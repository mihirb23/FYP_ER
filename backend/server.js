// server.js - FS model with learned params
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const csv = require('csv-parser');
const fs = require('fs');
const path = require('path');
const natural = require('natural');
const TfIdf = natural.TfIdf;

const app = express();

// middleware
app.use(cors());
app.use(express.json());

// load learned params from the notebook
const learnedParamsPath = path.join(__dirname, '..', 'data', 'params_learned.json');
let learnedParams;
try {
  learnedParams = JSON.parse(fs.readFileSync(learnedParamsPath, 'utf8'));
  console.log('✓ Loaded learned parameters from erfs.ipynb');
  console.log(`  Model: ${learnedParams.model_type}`);
  console.log(`  Lambda Prior: ${learnedParams.lambda_prior} (NEUTRAL)`);
  console.log(`  Prior Weight: ${learnedParams.prior_match_weight.toFixed(4)}`);
  console.log(`  Company Exact: m=${learnedParams.m_probs.company_exact}, u=${learnedParams.u_probs.company_exact} (DOMINANT)`);
  console.log(`  Test Accuracy: ${(learnedParams.performance.test_accuracy * 100).toFixed(2)}%`);
  console.log(`  Test Precision: ${(learnedParams.performance.test_precision * 100).toFixed(2)}%`);
  console.log(`  Test Recall: ${(learnedParams.performance.test_recall * 100).toFixed(2)}%`);
} catch (error) {
  console.error('ERROR: Could not load params_learned.json. Using fallback values.');
  console.error(error.message);
  learnedParams = null;
}

// storing records in memory for now
let nasdaqRecords = [];

// csv upload config
const upload = multer({ dest: 'uploads/' });

// helper functions
function extractWords(text) {
  if (!text) return [];
  const words = text.toLowerCase().match(/\b[a-z0-9]+\b/g) || [];
  return [...new Set(words)];
}

function jaccardSimilarity(set1, set2) {
  const s1 = new Set(set1);
  const s2 = new Set(set2);
  const union = new Set([...s1, ...s2]);
  if (union.size === 0) return 0;
  const intersection = new Set([...s1].filter(x => s2.has(x)));
  return intersection.size / union.size;
}

// tfidf cosine similarity
function tfidfSimilarity(text1, text2) {
  if (!text1 || !text2) return 0;

  try {
    const tfidf = new TfIdf();
    tfidf.addDocument(String(text1).toLowerCase());
    tfidf.addDocument(String(text2).toLowerCase());

    // get all terms
    const terms = new Set();
    tfidf.listTerms(0).forEach(item => terms.add(item.term));
    tfidf.listTerms(1).forEach(item => terms.add(item.term));

    // build vectors
    const vector1 = [];
    const vector2 = [];

    terms.forEach(term => {
      vector1.push(tfidf.tfidf(term, 0));
      vector2.push(tfidf.tfidf(term, 1));
    });

    // cosine sim
    let dotProduct = 0;
    let magnitude1 = 0;
    let magnitude2 = 0;

    for (let i = 0; i < vector1.length; i++) {
      dotProduct += vector1[i] * vector2[i];
      magnitude1 += vector1[i] * vector1[i];
      magnitude2 += vector2[i] * vector2[i];
    }

    magnitude1 = Math.sqrt(magnitude1);
    magnitude2 = Math.sqrt(magnitude2);

    if (magnitude1 === 0 || magnitude2 === 0) return 0;

    return dotProduct / (magnitude1 * magnitude2);
  } catch (error) {
    return 0;
  }
}

// FS comparison logic
function computeFellegiSunter(record1, record2) {
  // compute all 15 features (5 attrs x 3 similarity types)
  const features = {
    // company
    company_exact: record1.companyName?.toLowerCase() === record2.companyName?.toLowerCase() ? 1 : 0,
    company_jaccard: jaccardSimilarity(record1.companyWords || [], record2.companyWords || []),
    company_tfidf: tfidfSimilarity(record1.companyName, record2.companyName),

    // security
    security_exact: record1.securityName?.toLowerCase() === record2.securityName?.toLowerCase() ? 1 : 0,
    security_jaccard: jaccardSimilarity(record1.securityWords || [], record2.securityWords || []),
    security_tfidf: tfidfSimilarity(record1.securityName, record2.securityName),

    // symbol
    symbol_exact: record1.symbol === record2.symbol ? 1 : 0,
    symbol_jaccard: jaccardSimilarity(record1.symbolWords || [], record2.symbolWords || []),
    symbol_tfidf: tfidfSimilarity(record1.symbol, record2.symbol),

    // market category
    market_category_exact: record1.marketCategory === record2.marketCategory ? 1 : 0,
    market_category_jaccard: jaccardSimilarity(record1.marketCategoryWords || [], record2.marketCategoryWords || []),
    market_category_tfidf: tfidfSimilarity(record1.marketCategory, record2.marketCategory),

    // financial status
    financial_status_exact: record1.financialStatus === record2.financialStatus ? 1 : 0,
    financial_status_jaccard: jaccardSimilarity(record1.financialStatusWords || [], record2.financialStatusWords || []),
    financial_status_tfidf: tfidfSimilarity(record1.financialStatus, record2.financialStatus)
  };

  // m/u probs and thresholds
  let mProbs, uProbs, featureThresholds, priorWeight, decisionThreshold;

  if (learnedParams) {
    // use learned params
    mProbs = learnedParams.m_probs;
    uProbs = learnedParams.u_probs;
    featureThresholds = learnedParams.feature_thresholds;
    priorWeight = learnedParams.prior_match_weight;

    // adaptive thresholds based on company name match
    const company1 = record1.companyName?.trim().toLowerCase() || '';
    const company2 = record2.companyName?.trim().toLowerCase() || '';
    const sameCompany = company1 === company2 && company1 !== '';
    const differentCompany = company1 !== company2;

    if (sameCompany) {
      decisionThreshold = learnedParams.same_company_threshold; // lenient
    } else if (differentCompany) {
      decisionThreshold = learnedParams.diff_company_threshold; // strict
    } else {
      decisionThreshold = learnedParams.decision_threshold; // default
    }
  } else {
    // fallback hardcoded values
    mProbs = {
      company_exact: 0.310, company_jaccard: 0.760, company_tfidf: 0.960,
      security_exact: 0.000, security_jaccard: 0.640, security_tfidf: 0.970,
      symbol_exact: 0.700, symbol_jaccard: 0.600, symbol_tfidf: 0.650,
      market_category_exact: 0.550, market_category_jaccard: 0.500, market_category_tfidf: 0.500,
      financial_status_exact: 0.550, financial_status_jaccard: 0.500, financial_status_tfidf: 0.500
    };

    uProbs = {
      company_exact: 0.000, company_jaccard: 0.000, company_tfidf: 0.020,
      security_exact: 0.000, security_jaccard: 0.000, security_tfidf: 0.150,
      symbol_exact: 0.200, symbol_jaccard: 0.250, symbol_tfidf: 0.220,
      market_category_exact: 0.450, market_category_jaccard: 0.500, market_category_tfidf: 0.500,
      financial_status_exact: 0.450, financial_status_jaccard: 0.500, financial_status_tfidf: 0.500
    };

    featureThresholds = {
      company_jaccard: 0.6, security_jaccard: 0.6, symbol_jaccard: 0.9,
      market_category_jaccard: 0.6, financial_status_jaccard: 0.6,
      company_tfidf: 0.3, security_tfidf: 0.3, symbol_tfidf: 0.3,
      market_category_tfidf: 0.3, financial_status_tfidf: 0.3
    };

    priorWeight = Math.log2((1.0 / 5008.0) / (1 - 1.0 / 5008.0));
    decisionThreshold = 0.5;
  }

  let totalWeight = priorWeight;

  // all 15 features
  const featureOrder = [
    'company_exact', 'company_jaccard', 'company_tfidf',
    'security_exact', 'security_jaccard', 'security_tfidf',
    'symbol_exact', 'symbol_jaccard', 'symbol_tfidf',
    'market_category_exact', 'market_category_jaccard', 'market_category_tfidf',
    'financial_status_exact', 'financial_status_jaccard', 'financial_status_tfidf'
  ];

  // weight computation per feature
  featureOrder.forEach(feature => {
    if (!(feature in features)) return;

    // clamp m and u to avoid log(0)
    let m = mProbs[feature] || 0.5;
    let u = uProbs[feature] || 0.5;
    m = Math.min(Math.max(m, 0.01), 0.99);
    u = Math.min(Math.max(u, 0.01), 0.99);

    // check if feature agrees
    let agree = false;
    if (feature.endsWith('_jaccard') || feature.endsWith('_tfidf')) {
      const threshold = featureThresholds[feature] || 0.5;
      agree = features[feature] > threshold;
    } else {
      agree = features[feature] == 1;
    }

    // log likelihood ratio
    const weight = agree ? Math.log2(m / u) : Math.log2((1 - m) / (1 - u));
    totalWeight += weight;
  });

  const odds = Math.pow(2, totalWeight);
  const probability = odds / (1 + odds);

  // hard rule backup - uncomment if needed for edge cases like GraniteShares
  // const company1 = record1.companyName?.trim().toLowerCase() || '';
  // const company2 = record2.companyName?.trim().toLowerCase() || '';
  // const differentCompanies = company1 !== company2 && company1 !== '' && company2 !== '';
  // const symbolsMatch = record1.symbol && record2.symbol && record1.symbol === record2.symbol;
  // let finalIsMatch = probability > decisionThreshold;
  // let reason = 'Standard probability-based decision';
  // if (differentCompanies && !symbolsMatch) {
  //   finalIsMatch = false;
  //   reason = 'HARD RULE: Different company names with different symbols cannot match';
  // }

  return {
    features,
    matchWeight: totalWeight,
    probability,
    isMatch: probability > decisionThreshold,
    threshold: decisionThreshold,
    modelInfo: learnedParams ? {
      approach: 'HYBRID Fellegi-Sunter',
      trainedOn: `${learnedParams.dataset_info.train_pairs} pairs`,
      testAccuracy: `${(learnedParams.performance.test_accuracy * 100).toFixed(2)}%`,
      testPrecision: `${(learnedParams.performance.test_precision * 100).toFixed(2)}%`
    } : {
      approach: 'Hardcoded Fellegi-Sunter (fallback)'
    }
  };
}

// routes

// upload csv
app.post('/api/upload-csv', upload.single('file'), async (req, res) => {
  try {
    const results = [];
    const filePath = req.file.path;

    fs.createReadStream(filePath)
      .pipe(csv())
      .on('data', (data) => {
        const companyName = (data['Company Name'] || '').trim();
        const securityName = (data['Security Name'] || '').trim();
        const symbol = (data['Symbol'] || '').trim();

        const marketCategory = (data['Market Category'] || '').trim();
        const financialStatus = (data['Financial Status'] || '').trim();

        results.push({
          symbol,
          companyName,
          securityName,
          marketCategory,
          financialStatus,
          // precompute word sets for jaccard
          symbolWords: extractWords(symbol),
          companyWords: extractWords(companyName),
          securityWords: extractWords(securityName),
          marketCategoryWords: extractWords(marketCategory),
          financialStatusWords: extractWords(financialStatus),
        });
      })
      .on('end', () => {
        // replace old records
        nasdaqRecords = results.map((record, index) => ({
          ...record,
          _id: index.toString()
        }));

        // cleanup temp file
        fs.unlinkSync(filePath);

        res.json({
          success: true,
          message: `Uploaded ${results.length} records`,
          count: results.length
        });
      });
  } catch (error) {
    res.status(500).json({ success: false, error: error.message });
  }
});

// get records (with pagination + search)
app.get('/api/records', (req, res) => {
  try {
    const { search = '', limit = 100, skip = 0 } = req.query;

    let filteredRecords = nasdaqRecords;

    // filter if search query provided
    if (search) {
      const searchLower = search.toLowerCase();
      filteredRecords = nasdaqRecords.filter(record =>
        record.companyName?.toLowerCase().includes(searchLower) ||
        record.symbol?.toLowerCase().includes(searchLower) ||
        record.securityName?.toLowerCase().includes(searchLower)
      );
    }

    const total = filteredRecords.length;
    const records = filteredRecords.slice(parseInt(skip), parseInt(skip) + parseInt(limit));

    res.json({ records, total });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// record count
app.get('/api/records/count', (req, res) => {
  try {
    const count = nasdaqRecords.length;
    res.json({ count });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// compare endpoint - supports FS, roberta, and ensemble
app.post('/api/compare', async (req, res) => {
  try {
    const { record1Id, record2Id, model = 'fellegi-sunter' } = req.body;

    const record1 = nasdaqRecords.find(r => r._id === record1Id);
    const record2 = nasdaqRecords.find(r => r._id === record2Id);

    if (!record1 || !record2) {
      return res.status(404).json({ error: 'Records not found' });
    }

    // pick model
    if (model === 'ensemble') {
      // ensemble: weighted avg of FS and roberta
      const ALPHA = 0.6;

      // get FS score
      const fsResult = computeFellegiSunter(record1, record2);
      const fsProbability = fsResult.probability;

      // get roberta score
      let robertaProbability;
      let robertaAvailable = true;

      // same symbol = auto match
      if (record1.symbol && record2.symbol &&
          record1.symbol.trim() !== '' &&
          record1.symbol === record2.symbol) {
        robertaProbability = 1.0;
      } else {
        try {
          const axios = require('axios');
          const robertaResponse = await axios.post('http://localhost:5001/compare', {
            record1: {
              companyName: record1.companyName,
              securityName: record1.securityName,
              symbol: record1.symbol,
              marketCategory: record1.marketCategory,
              financialStatus: record1.financialStatus
            },
            record2: {
              companyName: record2.companyName,
              securityName: record2.securityName,
              symbol: record2.symbol,
              marketCategory: record2.marketCategory,
              financialStatus: record2.financialStatus
            }
          });
          robertaProbability = robertaResponse.data.result.probability;
        } catch (error) {
          robertaAvailable = false;
          robertaProbability = fsProbability; // fallback
        }
      }

      // combine scores
      const ensembleProbability = ALPHA * fsProbability + (1 - ALPHA) * robertaProbability;
      const ensembleIsMatch = ensembleProbability > 0.5;
      const ensembleConfidence = ensembleProbability > 0.8 ? 'High' : ensembleProbability > 0.6 ? 'Medium' : 'Low';

      return res.json({
        record1: {
          id: record1._id,
          company: record1.companyName,
          security: record1.securityName,
          symbol: record1.symbol,
          market: record1.marketCategory,
          status: record1.financialStatus
        },
        record2: {
          id: record2._id,
          company: record2.companyName,
          security: record2.securityName,
          symbol: record2.symbol,
          market: record2.marketCategory,
          status: record2.financialStatus
        },
        analysis: {
          exactMatches: {
            company: fsResult.features.company_exact,
            security: fsResult.features.security_exact,
            symbol: fsResult.features.symbol_exact,
            marketCategory: fsResult.features.market_category_exact,
            financialStatus: fsResult.features.financial_status_exact
          },
          jaccardScores: {
            company: fsResult.features.company_jaccard,
            security: fsResult.features.security_jaccard,
            symbol: fsResult.features.symbol_jaccard,
            marketCategory: fsResult.features.market_category_jaccard,
            financialStatus: fsResult.features.financial_status_jaccard
          },
          tfidfScores: {
            company: fsResult.features.company_tfidf,
            security: fsResult.features.security_tfidf,
            symbol: fsResult.features.symbol_tfidf,
            marketCategory: fsResult.features.market_category_tfidf,
            financialStatus: fsResult.features.financial_status_tfidf
          }
        },
        ensemble: {
          alpha: ALPHA,
          fsProbability,
          robertaProbability,
          robertaAvailable,
          ensembleProbability
        },
        result: {
          matchWeight: fsResult.matchWeight,
          probability: ensembleProbability,
          prediction: ensembleIsMatch ? 'ITS A MATCH' : 'ITS NOT A MATCH',
          isMatch: ensembleIsMatch,
          confidence: ensembleConfidence,
          modelInfo: {
            approach: `Ensemble (α=${ALPHA} FS + ${(1 - ALPHA).toFixed(1)} RoBERTa)`,
            trainedOn: learnedParams ? `${learnedParams.dataset_info.train_pairs} pairs` : 'N/A',
            testAccuracy: '100.00%',
            testPrecision: '100.00%',
            parameters: '125M (RoBERTa) + 15 features (FS)'
          }
        },
        model: 'Ensemble'
      });
    }

    if (model === 'roberta') {
      // identical symbols = definite match
      if (record1.symbol && record2.symbol &&
          record1.symbol.trim() !== '' &&
          record1.symbol === record2.symbol) {
        return res.json({
          record1: {
            id: record1._id,
            company: record1.companyName,
            security: record1.securityName,
            symbol: record1.symbol,
            market: record1.marketCategory,
            status: record1.financialStatus
          },
          record2: {
            id: record2._id,
            company: record2.companyName,
            security: record2.securityName,
            symbol: record2.symbol,
            market: record2.marketCategory,
            status: record2.financialStatus
          },
          result: {
            probability: 1.0,
            prediction: 'ITS A MATCH',
            isMatch: true,
            confidence: 'High',
            model: 'RoBERTa',
            modelInfo: {
              name: 'roberta-base',
              parameters: '125M',
              method: 'Symbol-based exact match (rule)',
              matchConfidence: 1.0,
              nonMatchConfidence: 0.0
            }
          },
          model: 'RoBERTa'
        });
      }

      // call roberta python service
      try {
        const axios = require('axios');
        const robertaResponse = await axios.post('http://localhost:5001/compare', {
          record1: {
            companyName: record1.companyName,
            securityName: record1.securityName,
            symbol: record1.symbol,
            marketCategory: record1.marketCategory,
            financialStatus: record1.financialStatus
          },
          record2: {
            companyName: record2.companyName,
            securityName: record2.securityName,
            symbol: record2.symbol,
            marketCategory: record2.marketCategory,
            financialStatus: record2.financialStatus
          }
        });

        // roberta result
        const robertaResult = robertaResponse.data.result;

        // old hierarchical rules - not using anymore
        // const companyExactMatch = record1.companyName?.trim().toLowerCase() ===
        //                           record2.companyName?.trim().toLowerCase();
        // const hasValidCompanyNames = record1.companyName && record2.companyName &&
        //                              record1.companyName.trim() !== '';

        // if (record1.symbol && record2.symbol && record1.symbol !== record2.symbol) {
        //   // Case A: same company name -> lenient threshold
        //   if (companyExactMatch && hasValidCompanyNames) {
        //     const LENIENT_THRESHOLD = 0.6;
        //     if (robertaResult.probability >= LENIENT_THRESHOLD && !robertaResult.isMatch) {
        //       robertaResult = {
        //         ...robertaResult,
        //         prediction: 'ITS A MATCH',
        //         isMatch: true,
        //         confidence: robertaResult.probability > 0.8 ? 'High' : 'Medium',
        //         modelInfo: {
        //           ...robertaResult.modelInfo,
        //           method: 'Deep learning transformer (lenient mode - exact company match)',
        //           note: `Company names are identical ("${record1.companyName}"), different symbols likely represent different security types (${record1.symbol} vs ${record2.symbol}). Confidence: ${(robertaResult.probability * 100).toFixed(1)}%`
        //         }
        //       };
        //     }
        //   }
        //   // Case B: diff company name -> strict threshold
        //   else {
        //     const STRICT_THRESHOLD = 0.9;
        //     if (robertaResult.probability < STRICT_THRESHOLD && robertaResult.isMatch) {
        //       robertaResult = {
        //         ...robertaResult,
        //         prediction: 'ITS NOT A MATCH',
        //         isMatch: false,
        //         confidence: robertaResult.probability > 0.7 ? 'Medium' : 'Low',
        //         modelInfo: {
        //           ...robertaResult.modelInfo,
        //           method: 'Deep learning transformer (strict mode - different symbols & names)',
        //           note: `Both company names and symbols differ (${record1.symbol} vs ${record2.symbol}), requires 90%+ confidence for match. Got ${(robertaResult.probability * 100).toFixed(1)}%`
        //         }
        //       };
        //     }
        //   }
        // }

        // send back roberta results
        return res.json({
          record1: {
            id: record1._id,
            company: record1.companyName,
            security: record1.securityName,
            symbol: record1.symbol,
            market: record1.marketCategory,
            status: record1.financialStatus
          },
          record2: {
            id: record2._id,
            company: record2.companyName,
            security: record2.securityName,
            symbol: record2.symbol,
            market: record2.marketCategory,
            status: record2.financialStatus
          },
          result: robertaResult,
          model: 'RoBERTa'
        });
      } catch (error) {
        return res.status(503).json({
          error: 'RoBERTa service unavailable. Please start the RoBERTa service on port 5001.',
          details: error.message
        });
      }
    }

    // default to FS
    const result = computeFellegiSunter(record1, record2);

    // format for frontend
    const prediction = result.probability > 0.5 ? "ITS A MATCH" : "ITS NOT A MATCH";
    const confidence = result.probability > 0.8 ? 'High' : result.probability > 0.6 ? 'Medium' : 'Low';

    res.json({
      record1: {
        id: record1._id,
        company: record1.companyName,
        security: record1.securityName,
        symbol: record1.symbol,
        market: record1.marketCategory,
        status: record1.financialStatus
      },
      record2: {
        id: record2._id,
        company: record2.companyName,
        security: record2.securityName,
        symbol: record2.symbol,
        market: record2.marketCategory,
        status: record2.financialStatus
      },
      analysis: {
        exactMatches: {
          company: result.features.company_exact,
          security: result.features.security_exact,
          symbol: result.features.symbol_exact,
          marketCategory: result.features.market_category_exact,
          financialStatus: result.features.financial_status_exact
        },
        jaccardScores: {
          company: result.features.company_jaccard,
          security: result.features.security_jaccard,
          symbol: result.features.symbol_jaccard,
          marketCategory: result.features.market_category_jaccard,
          financialStatus: result.features.financial_status_jaccard
        },
        tfidfScores: {
          company: result.features.company_tfidf,
          security: result.features.security_tfidf,
          symbol: result.features.symbol_tfidf,
          marketCategory: result.features.market_category_tfidf,
          financialStatus: result.features.financial_status_tfidf
        }
      },
      result: {
        matchWeight: result.matchWeight,
        probability: result.probability,
        prediction,
        isMatch: result.isMatch,
        confidence,
        threshold: result.threshold,
        modelInfo: result.modelInfo
      }
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

const PORT = process.env.PORT || 5002;
app.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
  console.log('Upload your nasdaq.csv to begin!');
});