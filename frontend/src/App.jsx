// src/App.jsx
import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Search, ArrowRight, Loader2, Upload } from 'lucide-react';
import './App.css';

const API_URL = 'http://localhost:5002/api';

function App() {
  const [records, setRecords] = useState([]);
  const [totalRecords, setTotalRecords] = useState(0);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [record1, setRecord1] = useState(null);
  const [record2, setRecord2] = useState(null);
  const [result, setResult] = useState(null);
  const [searchTerm1, setSearchTerm1] = useState('');
  const [searchTerm2, setSearchTerm2] = useState('');
  const [filteredRecords1, setFilteredRecords1] = useState([]);
  const [filteredRecords2, setFilteredRecords2] = useState([]);
  const [selectedModel, setSelectedModel] = useState('fellegi-sunter');

  useEffect(() => {
    fetchRecordCount();
  }, []);

  useEffect(() => {
    if (searchTerm1) {
      searchRecords(searchTerm1, 1);
    } else {
      setFilteredRecords1([]);
    }
  }, [searchTerm1]);

  useEffect(() => {
    if (searchTerm2) {
      searchRecords(searchTerm2, 2);
    } else {
      setFilteredRecords2([]);
    }
  }, [searchTerm2]);

  const fetchRecordCount = async () => {
    try {
      const response = await axios.get(`${API_URL}/records/count`);
      setTotalRecords(response.data.count);
    } catch (error) {
      console.error('Error fetching count:', error);
    }
  };

  const searchRecords = async (search, panel) => {
    if (!search) return;
    
    try {
      setLoading(true);
      const response = await axios.get(`${API_URL}/records`, {
        params: { search, limit: 100 }
      });
      
      const formattedRecords = response.data.records.map(r => ({
        id: r._id,
        company: r.companyName || '',
        security: r.securityName || '',
        symbol: r.symbol || '',
        market: r.marketCategory || '',
        status: r.financialStatus || ''
      }));

      if (panel === 1) {
        setFilteredRecords1(formattedRecords);
      } else {
        setFilteredRecords2(formattedRecords);
      }
    } catch (error) {
      console.error('Error searching records:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    try {
      setUploading(true);
      const response = await axios.post(`${API_URL}/upload-csv`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      alert(`Successfully uploaded ${response.data.count} records`);
      fetchRecordCount();
    } catch (error) {
      alert('Error uploading file: ' + error.message);
    } finally {
      setUploading(false);
    }
  };

  const compareRecords = async () => {
    if (!record1 || !record2) return;

    try {
      setLoading(true);
      const response = await axios.post(`${API_URL}/compare`, {
        record1Id: record1.id,
        record2Id: record2.id,
        model: selectedModel
      });
      setResult(response.data);
    } catch (error) {
      alert('Error comparing records: ' + error.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <div className="container">
        {/* Header */}
        <div className="header">
          <h1>Entity Resolution</h1>
          <p className="subtitle">
            Compare company records using Fellegi-Sunter, RoBERTa, or Ensemble models
          </p>
          <div className="stats">
            <span>{totalRecords.toLocaleString()} records in database</span>
            <label className="upload-btn">
              <Upload size={16} />
              {uploading ? 'Uploading...' : 'Upload CSV'}
              <input
                type="file"
                accept=".csv"
                onChange={handleFileUpload}
                disabled={uploading}
                style={{ display: 'none' }}
              />
            </label>
          </div>
        </div>

        {/* Selection Grid */}
        <div className="selection-grid">
          {/* Record 1 */}
          <div className="record-panel">
            <h2>Record One</h2>
            
            <div className="search-box">
              <Search size={16} />
              <input
                type="text"
                placeholder="Search companies, symbols, securities..."
                value={searchTerm1}
                onChange={(e) => setSearchTerm1(e.target.value)}
              />
            </div>

            <div className="record-list">
              {filteredRecords1.length > 0 ? (
                filteredRecords1.map((record) => (
                  <button
                    key={record.id}
                    onClick={() => setRecord1(record)}
                    className={`record-item ${record1?.id === record.id ? 'selected' : ''}`}
                  >
                    <div className="record-company">{record.company}</div>
                    <div className="record-meta">{record.symbol} · {record.security}</div>
                  </button>
                ))
              ) : searchTerm1 ? (
                <div className="empty-state">
                  {loading ? 'Searching...' : 'No records found'}
                </div>
              ) : (
                <div className="empty-state">Start typing to search</div>
              )}
            </div>

            {record1 && (
              <div className="record-details">
                <div><span>Company:</span> {record1.company}</div>
                <div><span>Security:</span> {record1.security}</div>
                <div><span>Symbol:</span> {record1.symbol}</div>
                <div><span>Market:</span> {record1.market}</div>
                <div><span>Status:</span> {record1.status}</div>
              </div>
            )}
          </div>

          {/* Record 2 */}
          <div className="record-panel">
            <h2>Record Two</h2>
            
            <div className="search-box">
              <Search size={16} />
              <input
                type="text"
                placeholder="Search companies, symbols, securities..."
                value={searchTerm2}
                onChange={(e) => setSearchTerm2(e.target.value)}
              />
            </div>

            <div className="record-list">
              {filteredRecords2.length > 0 ? (
                filteredRecords2.map((record) => (
                  <button
                    key={record.id}
                    onClick={() => setRecord2(record)}
                    className={`record-item ${record2?.id === record.id ? 'selected' : ''}`}
                  >
                    <div className="record-company">{record.company}</div>
                    <div className="record-meta">{record.symbol} · {record.security}</div>
                  </button>
                ))
              ) : searchTerm2 ? (
                <div className="empty-state">
                  {loading ? 'Searching...' : 'No records found'}
                </div>
              ) : (
                <div className="empty-state">Start typing to search</div>
              )}
            </div>

            {record2 && (
              <div className="record-details">
                <div><span>Company:</span> {record2.company}</div>
                <div><span>Security:</span> {record2.security}</div>
                <div><span>Symbol:</span> {record2.symbol}</div>
                <div><span>Market:</span> {record2.market}</div>
                <div><span>Status:</span> {record2.status}</div>
              </div>
            )}
          </div>
        </div>

        {/* Model Selection and Compare Button */}
        <div className="compare-section">
          <div className="model-selector">
            <label>Select Model:</label>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="model-select"
            >
              <option value="fellegi-sunter">Fellegi-Sunter (Probabilistic)</option>
              <option value="roberta">RoBERTa (Deep Learning)</option>
              <option value="ensemble">Ensemble (FS + RoBERTa)</option>
            </select>
          </div>
          <button
            onClick={compareRecords}
            disabled={!record1 || !record2 || loading}
            className="compare-btn"
          >
            {loading ? <Loader2 className="spin" size={16} /> : null}
            Compare Records
            <ArrowRight size={16} />
          </button>
        </div>

        {/* Results */}
        {result && result.result && (
          <div className="results-panel">
            <h2>Analysis Results</h2>

            <div className={`match-result ${result.result.isMatch ? 'match' : 'no-match'}`}>
              <div className="match-title">
                {result.result.prediction}
              </div>
              <div className="match-stats">
                Probability: {(result.result.probability * 100).toFixed(2)}%
                {result.result.matchWeight && ` · Weight: ${result.result.matchWeight.toFixed(4)}`}
                {` · Confidence: ${result.result.confidence}`}
                {result.model && ` · Model: ${result.model}`}
              </div>
              {result.result.modelInfo && (
                <div className="model-info">
                  <small>
                    {result.result.modelInfo.method} ({result.result.modelInfo.parameters} parameters)
                  </small>
                </div>
              )}
            </div>

            {result.analysis && <div className="features-grid">
              <div className="feature-group">
                <h3>Exact Matches</h3>
                <div className="feature-list">
                  <div className="feature-item">
                    <span>Company</span>
                    <span className={result.analysis.exactMatches.company ? 'match-yes' : 'match-no'}>
                      {result.analysis.exactMatches.company ? '✓' : '✗'}
                    </span>
                  </div>
                  <div className="feature-item">
                    <span>Security</span>
                    <span className={result.analysis.exactMatches.security ? 'match-yes' : 'match-no'}>
                      {result.analysis.exactMatches.security ? '✓' : '✗'}
                    </span>
                  </div>
                  <div className="feature-item">
                    <span>Symbol</span>
                    <span className={result.analysis.exactMatches.symbol ? 'match-yes' : 'match-no'}>
                      {result.analysis.exactMatches.symbol ? '✓' : '✗'}
                    </span>
                  </div>
                  <div className="feature-item">
                    <span>Market Category</span>
                    <span className={result.analysis.exactMatches.marketCategory ? 'match-yes' : 'match-no'}>
                      {result.analysis.exactMatches.marketCategory ? '✓' : '✗'}
                    </span>
                  </div>
                  <div className="feature-item">
                    <span>Financial Status</span>
                    <span className={result.analysis.exactMatches.financialStatus ? 'match-yes' : 'match-no'}>
                      {result.analysis.exactMatches.financialStatus ? '✓' : '✗'}
                    </span>
                  </div>
                </div>
              </div>

              <div className="feature-group">
                <h3>Jaccard Similarity</h3>
                <div className="feature-list">
                  <div className="feature-item">
                    <span>Company</span>
                    <span>{(result.analysis.jaccardScores.company * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Security</span>
                    <span>{(result.analysis.jaccardScores.security * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Symbol</span>
                    <span>{(result.analysis.jaccardScores.symbol * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Market Category</span>
                    <span>{(result.analysis.jaccardScores.marketCategory * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Financial Status</span>
                    <span>{(result.analysis.jaccardScores.financialStatus * 100).toFixed(0)}%</span>
                  </div>
                </div>
              </div>

              <div className="feature-group">
                <h3>TF-IDF Similarity</h3>
                <div className="feature-list">
                  <div className="feature-item">
                    <span>Company</span>
                    <span>{(result.analysis.tfidfScores.company * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Security</span>
                    <span>{(result.analysis.tfidfScores.security * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Symbol</span>
                    <span>{(result.analysis.tfidfScores.symbol * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Market Category</span>
                    <span>{(result.analysis.tfidfScores.marketCategory * 100).toFixed(0)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>Financial Status</span>
                    <span>{(result.analysis.tfidfScores.financialStatus * 100).toFixed(0)}%</span>
                  </div>
                </div>
              </div>

              <div className="feature-group">
                <h3>Methodology</h3>
                <p className="methodology-text">
                  The Fellegi-Sunter model computes probabilistic weights based on field agreement patterns,
                  learned from labeled training data (15 features total).
                </p>
              </div>
            </div>}

            {result.ensemble && (
              <div className="ensemble-breakdown">
                <h3>Ensemble Breakdown</h3>
                <div className="feature-list">
                  <div className="feature-item">
                    <span>Fellegi-Sunter (α={result.ensemble.alpha})</span>
                    <span>{(result.ensemble.fsProbability * 100).toFixed(2)}%</span>
                  </div>
                  <div className="feature-item">
                    <span>RoBERTa (α={((1 - result.ensemble.alpha).toFixed(1))})</span>
                    <span>
                      {result.ensemble.robertaAvailable
                        ? `${(result.ensemble.robertaProbability * 100).toFixed(2)}%`
                        : 'Unavailable (using FS fallback)'}
                    </span>
                  </div>
                  <div className="feature-item" style={{ fontWeight: 'bold' }}>
                    <span>Combined</span>
                    <span>{(result.ensemble.ensembleProbability * 100).toFixed(2)}%</span>
                  </div>
                </div>
              </div>
            )}

            {!result.analysis && result.model === 'RoBERTa' && (
              <div className="roberta-info">
                <p className="methodology-text">
                  RoBERTa uses deep learning with 125M parameters to learn representations automatically.
                  No manual feature engineering required - the model learns complex patterns from the data.
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;