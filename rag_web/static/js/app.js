// RAG Web 前端逻辑

// 全局状态
const state = {
    files: [],
    selectedFiles: new Set(),
    isIndexing: false,
    isReady: false
};

// DOM 元素
const elements = {
    dropZone: document.getElementById('dropZone'),
    fileInput: document.getElementById('fileInput'),
    fileList: document.getElementById('fileList'),
    uploadProgress: document.getElementById('uploadProgress'),
    indexProgress: document.getElementById('indexProgress'),
    buildIndexBtn: document.getElementById('buildIndex'),
    clearAllBtn: document.getElementById('clearAll'),
    refreshFilesBtn: document.getElementById('refreshFiles'),
    chatMessages: document.getElementById('chatMessages'),
    queryInput: document.getElementById('queryInput'),
    sendQueryBtn: document.getElementById('sendQuery'),
    statusBadge: document.getElementById('statusBadge'),
    indexedCount: document.getElementById('indexedCount'),
    useHyde: document.getElementById('useHyde'),
    useRerank: document.getElementById('useRerank'),
    useHydeStatus: document.getElementById('useHydeStatus'),
    toast: document.getElementById('toast')
};

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    initEventListeners();
    loadFiles();
});

// 事件监听
function initEventListeners() {
    // 文件上传
    elements.dropZone.addEventListener('click', () => elements.fileInput.click());
    elements.fileInput.addEventListener('change', handleFileSelect);
    
    // 拖拽上传
    elements.dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.dropZone.classList.add('dragover');
    });
    
    elements.dropZone.addEventListener('dragleave', () => {
        elements.dropZone.classList.remove('dragover');
    });
    
    elements.dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.dropZone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });
    
    // 按钮事件
    elements.buildIndexBtn.addEventListener('click', buildIndex);
    elements.clearAllBtn.addEventListener('click', clearAll);
    elements.refreshFilesBtn.addEventListener('click', loadFiles);
    elements.sendQueryBtn.addEventListener('click', sendQuery);
    
    // 输入框事件
    elements.queryInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendQuery();
        }
    });
    
    // 配置变更
    elements.useHyde.addEventListener('change', () => {
        elements.useHydeStatus.textContent = elements.useHyde.checked ? 'HyDE: 开启' : 'HyDE: 关闭';
    });
}

// 处理文件选择
function handleFileSelect(e) {
    handleFiles(e.target.files);
}

// 处理文件上传
async function handleFiles(files) {
    if (!files.length) return;
    
    const pdfFiles = Array.from(files).filter(f => f.name.endsWith('.pdf'));
    if (!pdfFiles.length) {
        showToast('请选择 PDF 文件', 'error');
        return;
    }
    
    const formData = new FormData();
    pdfFiles.forEach(file => formData.append('files', file));
    
    // 显示进度
    elements.uploadProgress.style.display = 'block';
    updateProgress(elements.uploadProgress, 0);
    
    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            updateProgress(elements.uploadProgress, 100);
            showToast(`成功上传 ${result.files.length} 个文件`, 'success');
            loadFiles();
        } else {
            showToast(result.error || '上传失败', 'error');
        }
    } catch (error) {
        showToast('上传出错: ' + error.message, 'error');
    } finally {
        setTimeout(() => {
            elements.uploadProgress.style.display = 'none';
        }, 1000);
        elements.fileInput.value = '';
    }
}

// 加载文件列表
async function loadFiles() {
    try {
        const response = await fetch('/api/files');
        const result = await response.json();
        
        if (result.success) {
            state.files = result.files;
            renderFileList();
        }
    } catch (error) {
        console.error('加载文件失败:', error);
    }
}

// 渲染文件列表
function renderFileList() {
    if (!state.files.length) {
        elements.fileList.innerHTML = '<p class="empty">暂无文件</p>';
        elements.buildIndexBtn.disabled = true;
        return;
    }
    
    elements.fileList.innerHTML = state.files.map(file => `
        <div class="file-item ${state.selectedFiles.has(file.filename) ? 'selected' : ''}" 
             data-filename="${file.filename}"
             onclick="toggleFileSelection('${file.filename}')">
            <div class="file-info">
                <div class="file-name">${file.filename}</div>
                <div class="file-meta">${formatFileSize(file.size)} · ${file.upload_time}</div>
            </div>
            <div class="file-actions" onclick="event.stopPropagation()">
                <button class="btn-delete" onclick="deleteFile('${file.filename}')">删除</button>
            </div>
        </div>
    `).join('');
    
    // 更新按钮状态
    elements.buildIndexBtn.disabled = state.selectedFiles.size === 0 || state.isIndexing;
}

// 切换文件选择
function toggleFileSelection(filename) {
    if (state.selectedFiles.has(filename)) {
        state.selectedFiles.delete(filename);
    } else {
        state.selectedFiles.add(filename);
    }
    renderFileList();
}

// 删除文件
async function deleteFile(filename) {
    if (!confirm(`确定要删除 ${filename} 吗？`)) return;
    
    try {
        const response = await fetch(`/api/delete/${encodeURIComponent(filename)}`, {
            method: 'DELETE'
        });
        
        const result = await response.json();
        
        if (result.success) {
            state.selectedFiles.delete(filename);
            showToast('删除成功', 'success');
            loadFiles();
        } else {
            showToast(result.error || '删除失败', 'error');
        }
    } catch (error) {
        showToast('删除出错: ' + error.message, 'error');
    }
}

// 生成向量库
async function buildIndex() {
    if (state.selectedFiles.size === 0) {
        showToast('请先选择要索引的文件', 'error');
        return;
    }
    
    state.isIndexing = true;
    elements.buildIndexBtn.disabled = true;
    elements.indexProgress.style.display = 'block';
    
    try {
        const response = await fetch('/api/index', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filenames: Array.from(state.selectedFiles),
                use_hyde: elements.useHyde.checked,
                use_rerank: elements.useRerank.checked
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            showToast('向量库生成成功！', 'success');
            state.isReady = true;
            updateStatus();
            elements.indexedCount.textContent = `已索引: ${result.indexed_files.length} 个文件`;
        } else {
            showToast(result.error || '生成失败', 'error');
        }
    } catch (error) {
        showToast('生成出错: ' + error.message, 'error');
    } finally {
        state.isIndexing = false;
        elements.buildIndexBtn.disabled = state.selectedFiles.size === 0;
        elements.indexProgress.style.display = 'none';
    }
}

// 清空所有
async function clearAll() {
    if (!confirm('确定要清空所有文件和向量库吗？此操作不可恢复！')) return;
    
    try {
        const response = await fetch('/api/clear', { method: 'POST' });
        const result = await response.json();
        
        if (result.success) {
            showToast('已清空所有数据', 'success');
            state.files = [];
            state.selectedFiles.clear();
            state.isReady = false;
            updateStatus();
            elements.indexedCount.textContent = '已索引: 0 个文件';
            renderFileList();
            elements.chatMessages.innerHTML = `
                <div class="welcome-message">
                    <h3>👋 欢迎使用 RAG Web</h3>
                    <p>使用步骤：</p>
                    <ol>
                        <li>左侧上传 PDF 文档（可多选）</li>
                        <li>点击"生成向量库"建立索引</li>
                        <li>在下方输入框提问</li>
                    </ol>
                </div>
            `;
        } else {
            showToast(result.error || '清空失败', 'error');
        }
    } catch (error) {
        showToast('清空出错: ' + error.message, 'error');
    }
}

// 发送查询
async function sendQuery() {
    const query = elements.queryInput.value.trim();
    if (!query) return;
    if (!state.isReady) {
        showToast('向量库未就绪，请先生成向量库', 'error');
        return;
    }
    
    // 添加用户消息
    addMessage('user', query);
    elements.queryInput.value = '';
    
    // 显示加载状态
    elements.sendQueryBtn.disabled = true;
    elements.sendQueryBtn.innerHTML = '<span class="loading"></span>';
    
    try {
        const response = await fetch('/api/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                use_hyde: elements.useHyde.checked
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            addMessage('ai', result.answer, result.sources);
        } else {
            addMessage('ai', `出错: ${result.error}`);
        }
    } catch (error) {
        addMessage('ai', `请求出错: ${error.message}`);
    } finally {
        elements.sendQueryBtn.disabled = false;
        elements.sendQueryBtn.innerHTML = '📤';
    }
}

// 添加消息到聊天区
function addMessage(type, content, sources = null) {
    const time = new Date().toLocaleTimeString('zh-CN', { 
        hour: '2-digit', 
        minute: '2-digit' 
    });
    
    let html = `
        <div class="message message-${type}">
            <div class="message-content">
                ${escapeHtml(content).replace(/\n/g, '<br>')}
            </div>
            <div class="message-time">${time}</div>
    `;
    
    if (sources && sources.length > 0) {
        html += `
            <div class="message-sources">
                <h4>📄 参考来源</h4>
                ${sources.map(s => `
                    <div class="source-item">
                        <div class="source-meta">
                            [${s.index}] ${s.section ? `章节: ${s.section}` : ''} 
                            ${s.page ? `页码: ${s.page}` : ''}
                            相似度: ${(s.score * 100).toFixed(1)}%
                        </div>
                        <div class="source-text">${escapeHtml(s.text)}</div>
                    </div>
                `).join('')}
            </div>
        `;
    }
    
    html += '</div>';
    
    // 移除欢迎消息
    const welcome = elements.chatMessages.querySelector('.welcome-message');
    if (welcome) welcome.remove();
    
    elements.chatMessages.insertAdjacentHTML('beforeend', html);
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

// 更新状态
function updateStatus() {
    if (state.isReady) {
        elements.statusBadge.textContent = '就绪';
        elements.statusBadge.classList.add('ready');
        elements.queryInput.disabled = false;
        elements.sendQueryBtn.disabled = false;
    } else {
        elements.statusBadge.textContent = '未就绪';
        elements.statusBadge.classList.remove('ready');
        elements.queryInput.disabled = true;
        elements.sendQueryBtn.disabled = true;
    }
}

// 更新进度条
function updateProgress(progressEl, percent) {
    progressEl.querySelector('.progress-fill').style.width = percent + '%';
    progressEl.querySelector('.progress-text').textContent = percent + '%';
}

// 显示 Toast
function showToast(message, type = 'info') {
    elements.toast.textContent = message;
    elements.toast.className = `toast ${type}`;
    elements.toast.classList.add('show');
    
    setTimeout(() => {
        elements.toast.classList.remove('show');
    }, 3000);
}

// 格式化文件大小
function formatFileSize(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// HTML 转义
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
