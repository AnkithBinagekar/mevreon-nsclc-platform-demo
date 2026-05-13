import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { ChevronDown, ChevronRight } from 'lucide-react';

export default function PatientCard({ patientId }) {
  const [data, setData] = useState(null);
  const [activeTab, setActiveTab] = useState('Imaging');
  const [evidenceOpen, setEvidenceOpen] = useState(true);

  useEffect(() => {
    api.get(`/patients/${patientId}`).then(res => setData(res.data));
  }, [patientId]);

  if (!data) return <div className="text-slate-500">Loading {patientId}...</div>;

  const getVal = (key, decimals = 2) => {
    const val = data[key];
    return typeof val === 'number' ? val.toFixed(decimals) : (val || 'N/A');
  };

  const tabs = [
    { id: 'Imaging', match: 'tumor_' },
    { id: 'RNA + signatures', match: 'sig_' },
    { id: 'Mutations + TMB', match: 'tx_' },
    { id: 'Clinical', match: 'age' }
  ];

  const tableData = Object.entries(data).filter(([key]) => key.includes(tabs.find(t => t.id === activeTab).match)).slice(0, 5);

  return (
    <div className="text-slate-300">
      {/* Streamlit Title */}
      <h3 className="text-xl font-bold text-white mb-6">
        {patientId} • {data.split || "TRAIN"} • <span className="text-slate-300 font-normal">Low-risk</span>
      </h3>

      {/* Streamlit Big Metrics */}
      <div className="flex gap-8 mb-8">
        <div>
          <p className="text-xs text-slate-400 mb-1 font-bold">Pred median PFS</p>
          <p className="text-4xl text-white">2000 d</p>
        </div>
        <div>
          <p className="text-xs text-slate-400 mb-1 font-bold">Pred median OS</p>
          <p className="text-4xl text-white">4000 d</p>
        </div>
        <div>
          <p className="text-xs text-slate-400 mb-1 font-bold">Observed PFS / OS</p>
          <p className="text-4xl text-white">{getVal('pfi_days', 0)} ...</p>
        </div>
      </div>

      {/* Streamlit Accordion */}
      <div className="border border-slate-700 rounded bg-[#1f2937]/50 mb-8 overflow-hidden">
        <button 
          onClick={() => setEvidenceOpen(!evidenceOpen)}
          className="w-full flex items-center gap-2 p-3 text-sm text-slate-300 hover:bg-slate-700/50 transition"
        >
          {evidenceOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
          Quick evidence (why the curve looks like this)
        </button>
        {evidenceOpen && (
          <div className="p-4 pt-0 border-t border-slate-700">
            <ul className="list-disc pl-5 space-y-3 text-sm mt-4">
              <li><strong className="text-white">Imaging:</strong> tumor volume={getVal('tumor_volume_ml')} mL</li>
              <li><strong className="text-white">Imaging:</strong> longest diameter={getVal('tumor_longest_diam_mm')} mm</li>
              <li><strong className="text-white">Omics signature:</strong> proliferation={getVal('sig_proliferation')}</li>
              <li><strong className="text-white">Omics signature:</strong> EMT/invasion={getVal('sig_emt_invasion')}</li>
              <li><strong className="text-white">Omics signature:</strong> hypoxia={getVal('sig_hypoxia')}</li>
              <li><strong className="text-white">Genomics:</strong> TMB={getVal('tmb')} mut/Mb</li>
            </ul>
          </div>
        )}
      </div>

      {/* Streamlit Red Tabs */}
      <div className="flex gap-4 border-b border-slate-700 mb-4 text-sm font-bold">
        {tabs.map(tab => (
          <button
            key={tab.id} onClick={() => setActiveTab(tab.id)}
            className={`pb-2 transition-colors ${activeTab === tab.id ? 'text-red-500 border-b-2 border-red-500' : 'text-slate-400 hover:text-slate-200'}`}
          >
            {tab.id}
          </button>
        ))}
      </div>

      {/* Streamlit Table */}
      <div className="border border-slate-700 rounded bg-[#1f2937] overflow-hidden">
        <div className="flex justify-between p-2 border-b border-slate-700 text-xs text-slate-400 font-bold bg-[#111827]">
          <span></span><span>value</span>
        </div>
        {tableData.map(([key, value]) => (
          <div key={key} className="flex justify-between p-3 border-b border-slate-700/50 text-sm">
            <span className="text-slate-300">{key}</span>
            <span className="text-white font-mono">{typeof value === 'number' ? value.toFixed(4) : value || '0'}</span>
          </div>
        ))}
      </div>
    </div>
  );
}