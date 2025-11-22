// Configuration will be loaded dynamically
let API_BASE = 'http://localhost:5000/api';

let cameraStream = null;
let isInitialized = false;

const elements = {
    webcam: document.getElementById('webcam'),
    overlayCanvas: document.getElementById('overlayCanvas'),
    videoOverlay: document.getElementById('video-overlay'),
    startBtn: document.getElementById('startBtn'),
    stopBtn: document.getElementById('stopBtn'),
    chatInput: document.getElementById('chatInput'),
    sendBtn: document.getElementById('sendBtn'),
    chatMessages: document.getElementById('chatMessages'),
    status: document.getElementById('status')
};

let detectionInterval = null;
let currentBbox = null;

// Load configuration on page load
async function loadConfig() {
    try {
        const response = await fetch('/api/config');
        const config = await response.json();
        API_BASE = `http://localhost:${config.server_port}/api`;
    } catch (error) {
        console.warn('Failed to load config, using default port 5000:', error);
        // Keep default API_BASE
    }
}

// Initialize config before any other operations
loadConfig();

function updateStatus(text, className) {
    elements.status.textContent = text;
    elements.status.className = `status ${className}`;
}

function addMessage(text, type) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}`;
    messageDiv.textContent = text;
    elements.chatMessages.appendChild(messageDiv);
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

async function initialize() {
    try {
        updateStatus('Initializing...', 'loading');
        
        const response = await fetch(`${API_BASE}/init`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });
        
        const data = await response.json();
        
        if (data.success) {
            isInitialized = true;
            updateStatus('Ready', 'ready');
            elements.chatInput.disabled = false;
            elements.sendBtn.disabled = false;
            addMessage('System initialized and ready! Ask me anything about what you see.', 'system');
        } else {
            throw new Error(data.error || 'Initialization failed');
        }
    } catch (error) {
        updateStatus('Error', 'not-ready');
        addMessage(`Error: ${error.message}`, 'system');
        console.error('Initialization error:', error);
    }
}

async function startCamera() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480 }
        });
        
        cameraStream = stream;
        elements.webcam.srcObject = stream;
        elements.webcam.style.display = 'block';
        elements.videoOverlay.classList.add('hidden');
        
        // Setup canvas overlay
        setupCanvasOverlay();
        
        elements.startBtn.disabled = true;
        elements.stopBtn.disabled = false;
        
        if (!isInitialized) {
            await initialize();
        }
        
        // Start periodic object detection
        startDetection();
    } catch (error) {
        addMessage(`Camera error: ${error.message}`, 'system');
        console.error('Camera error:', error);
    }
}

function stopCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }
    
    // Stop detection
    stopDetection();
    
    elements.webcam.srcObject = null;
    elements.webcam.style.display = 'none';
    elements.videoOverlay.classList.remove('hidden');
    
    // Clear bounding box
    clearBoundingBox();
    
    elements.startBtn.disabled = false;
    elements.stopBtn.disabled = true;
}

function setupCanvasOverlay() {
    const canvas = elements.overlayCanvas;
    const video = elements.webcam;
    
    function resizeCanvas() {
        if (video.videoWidth && video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
        }
    }
    
    video.addEventListener('loadedmetadata', resizeCanvas);
    video.addEventListener('resize', resizeCanvas);
    
    // Also resize on video play
    video.addEventListener('play', () => {
        setTimeout(resizeCanvas, 100);
    });
}

function drawBoundingBox(bbox) {
    if (!bbox) {
        clearBoundingBox();
        return;
    }
    
    const canvas = elements.overlayCanvas;
    const ctx = canvas.getContext('2d');
    const video = elements.webcam;
    
    // Make sure canvas is sized correctly
    if (video.videoWidth && video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
    }
    
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Draw bounding box (bbox is already in video coordinates)
    const [x1, y1, x2, y2] = bbox;
    const width = x2 - x1;
    const height = y2 - y1;
    
    // Draw rectangle
    ctx.strokeStyle = '#00ff00';
    ctx.lineWidth = 3;
    ctx.setLineDash([]);
    ctx.strokeRect(x1, y1, width, height);
    
    // Draw corners
    const cornerSize = 10;
    ctx.fillStyle = '#00ff00';
    
    // Top-left
    ctx.fillRect(x1 - cornerSize/2, y1 - cornerSize/2, cornerSize, cornerSize);
    // Top-right
    ctx.fillRect(x2 - cornerSize/2, y1 - cornerSize/2, cornerSize, cornerSize);
    // Bottom-left
    ctx.fillRect(x1 - cornerSize/2, y2 - cornerSize/2, cornerSize, cornerSize);
    // Bottom-right
    ctx.fillRect(x2 - cornerSize/2, y2 - cornerSize/2, cornerSize, cornerSize);
    
    currentBbox = bbox;
}

function clearBoundingBox() {
    const canvas = elements.overlayCanvas;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    currentBbox = null;
}

function startDetection() {
    // Detect immediately
    detectObject();
    
    // Then detect every 500ms
    detectionInterval = setInterval(detectObject, 500);
}

function stopDetection() {
    if (detectionInterval) {
        clearInterval(detectionInterval);
        detectionInterval = null;
    }
}

async function detectObject() {
    if (!isInitialized) return;
    
    try {
        const response = await fetch(`${API_BASE}/detect`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });
        
        const data = await response.json();
        
        if (data.success && data.detected && data.bbox) {
            // Draw bounding box on video
            drawBoundingBox(data.bbox);
        } else {
            // Clear bounding box if nothing detected
            clearBoundingBox();
        }
    } catch (error) {
        console.error('Detection error:', error);
        clearBoundingBox();
    }
}

async function sendMessage() {
    const question = elements.chatInput.value.trim();
    if (!question || !isInitialized) return;
    
    addMessage(question, 'user');
    elements.chatInput.value = '';
    elements.chatInput.disabled = true;
    elements.sendBtn.disabled = true;
    
    const loadingDiv = document.createElement('div');
    loadingDiv.className = 'message assistant';
    loadingDiv.innerHTML = '<span class="loading"></span> Processing...';
    elements.chatMessages.appendChild(loadingDiv);
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
    
    try {
        const response = await fetch(`${API_BASE}/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question })
        });
        
        const data = await response.json();
        
        loadingDiv.remove();
        
        if (data.success) {
            addMessage(data.answer, 'assistant');
            
            // Draw bounding box if provided
            if (data.bbox) {
                drawBoundingBox(data.bbox);
            }
        } else {
            addMessage(`Error: ${data.error}`, 'system');
        }
    } catch (error) {
        loadingDiv.remove();
        addMessage(`Error: ${error.message}`, 'system');
        console.error('Request error:', error);
    } finally {
        elements.chatInput.disabled = false;
        elements.sendBtn.disabled = false;
        elements.chatInput.focus();
    }
}

elements.startBtn.addEventListener('click', startCamera);
elements.stopBtn.addEventListener('click', stopCamera);
elements.sendBtn.addEventListener('click', sendMessage);

elements.chatInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !elements.sendBtn.disabled) {
        sendMessage();
    }
});

window.addEventListener('beforeunload', () => {
    stopCamera();
    if (isInitialized) {
        fetch(`${API_BASE}/shutdown`, { method: 'POST' }).catch(() => {});
    }
});
