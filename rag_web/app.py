"""
RAG Web - Flask 主应用
"""
import os
import json
import uuid
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from rag_core import RAGPipeline

# 配置
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf'}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH
app.config['SECRET_KEY'] = 'rag-web-secret-key'
CORS(app)

# 确保上传目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# RAG Pipeline 实例
rag_pipeline = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
def upload_files():
    """批量上传 PDF 文件"""
    if 'files' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    files = request.files.getlist('files')
    uploaded_files = []
    
    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            # 添加时间戳避免重名
            name, ext = os.path.splitext(filename)
            filename = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
            
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            uploaded_files.append({
                'filename': filename,
                'original_name': file.filename,
                'size': os.path.getsize(filepath),
                'path': filepath
            })
    
    return jsonify({
        'success': True,
        'message': f'成功上传 {len(uploaded_files)} 个文件',
        'files': uploaded_files
    })


@app.route('/api/index', methods=['POST'])
def index_files():
    """生成向量库"""
    global rag_pipeline
    
    data = request.json
    filenames = data.get('filenames', [])
    use_hyde = data.get('use_hyde', True)
    use_rerank = data.get('use_rerank', True)
    
    if not filenames:
        return jsonify({'error': '没有选择文件'}), 400
    
    try:
        # 初始化 RAG Pipeline
        rag_pipeline = RAGPipeline(
            use_hyde=use_hyde,
            use_rerank=use_rerank
        )
        
        indexed_files = []
        for filename in filenames:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            if os.path.exists(filepath):
                doc_id = rag_pipeline.index_pdf(filepath)
                indexed_files.append({
                    'filename': filename,
                    'doc_id': doc_id
                })
        
        return jsonify({
            'success': True,
            'message': f'成功索引 {len(indexed_files)} 个文件',
            'indexed_files': indexed_files
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/query', methods=['POST'])
def query():
    """问答接口"""
    global rag_pipeline
    
    if rag_pipeline is None:
        return jsonify({'error': '向量库未初始化，请先上传并索引文件'}), 400
    
    data = request.json
    query_text = data.get('query', '')
    use_hyde = data.get('use_hyde', True)
    
    if not query_text:
        return jsonify({'error': '问题不能为空'}), 400
    
    try:
        result = rag_pipeline.query(query_text, use_hyde=use_hyde)
        return jsonify({
            'success': True,
            'answer': result['answer'],
            'sources': result['sources']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/files', methods=['GET'])
def list_files():
    """列出已上传的文件"""
    files = []
    for filename in os.listdir(app.config['UPLOAD_FOLDER']):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.isfile(filepath):
            files.append({
                'filename': filename,
                'size': os.path.getsize(filepath),
                'upload_time': datetime.fromtimestamp(os.path.getctime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
            })
    
    # 按上传时间排序
    files.sort(key=lambda x: x['upload_time'], reverse=True)
    
    return jsonify({
        'success': True,
        'files': files,
        'total': len(files)
    })


@app.route('/api/clear', methods=['POST'])
def clear_all():
    """清空所有数据和向量库"""
    global rag_pipeline
    
    try:
        # 清空上传文件夹
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            if os.path.isfile(filepath):
                os.remove(filepath)
        
        # 清空向量库
        if rag_pipeline:
            rag_pipeline.clear_collection()
            rag_pipeline = None
        
        return jsonify({
            'success': True,
            'message': '已清空所有数据'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/delete/<filename>', methods=['DELETE'])
def delete_file(filename):
    """删除单个文件"""
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
    
    if os.path.exists(filepath):
        os.remove(filepath)
        return jsonify({
            'success': True,
            'message': f'已删除 {filename}'
        })
    else:
        return jsonify({'error': '文件不存在'}), 404


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """提供上传的文件下载"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
