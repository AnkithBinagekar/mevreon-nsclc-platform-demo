import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { Activity, Beaker, Dna, FileText, User } from 'lucide-react';

export default function PatientCard({ patientId }) {
  const [data, setData] = useState(null);
  const [activeTab, setActiveTab] = useState('Clinical');

  useEffect(() => {
    // Fetch the specific patient's data when the component loads
    api.get(`/patients/${patientId}`)
      .then(res => setData(res.data))
      .catch(err => console.error("Error fetching patient details:", err));
  }, [patientId]);

  if (!data) {
    return (
      <div className="bg-panel border border-slate-700 rounded-xl p-6 h-64 animate-pulse flex items-center justify-center mb-6">
        <p className="text-slate-500">Loading {patientId} profile...</p>
      </div>
    );
  }

  // Helper to extract data based on prefixes (just like Streamlit did)
  const getTabData = (prefix) => {
    return Object.entries(data)
      .filter(([key]) => key.startsWith(prefix) || key.includes(prefix))
      .slice(0, 8); // Just show the top 8 for the demo UI
  };

  const tabs = [
    { name: 'Clinical', icon: User, match: 'age' },
    { name: 'Imaging', icon: Activity, match: 'tumor_' },
    { name: 'RNA Sigs', icon: Dna, match: 'sig_' },
    { name: 'Treatment', icon: Beaker, match: 'tx_' }
  ];

  return (
    <div className="bg-panel border border-slate-700 rounded-xl p-6 shadow-2xl mb-6">
      {/* Header */}
      <div className="flex justify-between items-start mb-6">
        <div>
          <h2 className="text-2xl font-bold text-white flex items-center gap-3">
            {patientId} 
            <span className="text-xs px-2 py-1 bg-slate-800 text-slate-300 rounded border border-slate-600">
              {data.split || "TRAIN"}
            </span>
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Observed PFS: <span className="text-white">{data.pfi_days || 'Unknown'} days</span> | 
            Observed OS: <span className="text-white">{data.os_days || 'Unknown'} days</span>
          </p>
        </div>
      </div>

      {/* Multimodal Tabs Engine */}
      <div className="border-b border-slate-700 mb-4">
        <div className="flex gap-6">
          {tabs.map(tab => (
            <button
              key={tab.name}
              onClick={() => setActiveTab(tab.name)}
              className={`pb-3 text-sm font-medium flex items-center gap-2 border-b-2 transition-colors ${
                activeTab === tab.name 
                  ? 'border-accent text-accent' 
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <tab.icon size={16} />
              {tab.name}
            </button>
          ))}
        </div>
      </div>

      {/* Tab Content (The Evidence) */}
      <div className="bg-dark rounded p-4 border border-slate-800 min-h-[160px]">
        <div className="grid grid-cols-2 gap-x-8 gap-y-3">
          {getTabData(tabs.find(t => t.name === activeTab).match).map(([key, value]) => (
            <div key={key} className="flex justify-between items-center border-b border-slate-800 pb-2">
              <span className="text-slate-400 text-sm">{key.replace(/_/g, ' ')}</span>
              <span className="text-white font-mono text-sm">
                {typeof value === 'number' ? value.toFixed(2) : value || 'N/A'}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}