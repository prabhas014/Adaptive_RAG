import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import ReactMarkdown from 'react-markdown';
import { UploadCloud, FileText, Send, Scale, User, CheckCircle2, AlertCircle } from 'lucide-react';

const API_BASE_URL = 'http://localhost:8080/api';

function App() {
  const [messages, setMessages] = useState([
    { id: 1, text: "Greetings. I am your Legal RAG Assistant. Upload your case files or contracts, and I will assist you with legal inquiries.", sender: 'bot' }
  ]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [uploadStatus, setUploadStatus] = useState(null); // 'uploading', 'success', 'error'

  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping]);

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMsg = { id: Date.now(), text: input, sender: 'user' };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setIsTyping(true);

    try {
      const response = await axios.post(`${API_BASE_URL}/chat`, { question: userMsg.text });
      const botMsg = { id: Date.now() + 1, text: response.data.answer, sender: 'bot' };
      setMessages(prev => [...prev, botMsg]);
    } catch (error) {
      console.error("Chat error:", error);
      const errorMsg = { id: Date.now() + 1, text: "Sorry, I encountered an error while processing your request.", sender: 'bot', isError: true };
      setMessages(prev => [...prev, errorMsg]);
    } finally {
      setIsTyping(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleFileUpload = async (e) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    setUploadStatus('uploading');
    const formData = new FormData();

    // Convert FileList to Array and add to FormData
    const fileArray = Array.from(files);
    fileArray.forEach(file => {
      formData.append('files', file);
    });

    try {
      const response = await axios.post(`${API_BASE_URL}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      setUploadedFiles(prev => [...prev, ...response.data.files]);
      setUploadStatus('success');

      setTimeout(() => setUploadStatus(null), 3000);
    } catch (error) {
      console.error("Upload error:", error);
      setUploadStatus('error');
      setTimeout(() => setUploadStatus(null), 5000);
    }

    // Reset input
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="app-container">

      {/* Main Chat Area */}
      <div className="glass-panel chat-container">
        <div className="chat-header">
          <h1>
            <Scale className="text-accent" color="var(--accent-color)" size={32} />
            Legal Assistant RAG
          </h1>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.95rem', marginTop: '6px' }}>
            Query your legal contracts, case files, and compliance documents.
          </p>
        </div>

        <div className="chat-messages">
          {messages.map((msg) => (
            <div key={msg.id} className={`message ${msg.sender}`}>
              <div className="message-avatar">
                {msg.sender === 'user' ? <User size={20} color="#1a1a1a" /> : <Scale size={20} color="var(--accent-color)" />}
              </div>
              <div className="message-bubble markdown-body" style={msg.isError ? { borderColor: 'var(--error-color)', color: '#ff7b93' } : {}}>
                <ReactMarkdown>{msg.text}</ReactMarkdown>
              </div>
            </div>
          ))}

          {isTyping && (
            <div className="message bot">
              <div className="message-avatar">
                <Scale size={20} color="var(--accent-color)" />
              </div>
              <div className="message-bubble">
                <div className="loader">
                  <div className="loader-dot"></div>
                  <div className="loader-dot"></div>
                  <div className="loader-dot"></div>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="chat-input-container">
          <textarea
            placeholder="Ask a legal question regarding your documents..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isTyping}
          />
          <button
            className="send-btn"
            onClick={handleSend}
            disabled={!input.trim() || isTyping}
          >
            <Send size={20} />
          </button>
        </div>
      </div>

    </div>
  );
}

export default App;
