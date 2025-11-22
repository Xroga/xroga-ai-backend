from flask import Flask, request, jsonify
from flask_cors import CORS
import groq
import os
import json
from datetime import datetime
import logging

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # This allows your Hostinger frontend to call this API

# Initialize Groq client
client = groq.Client(api_key=os.environ.get("GROQ_API_KEY"))

class XrogaGroqAI:
    def __init__(self):
        self.conversation_history = []
    
    def get_groq_response(self, user_input):
        """Get response from Groq AI"""
        try:
            messages = [
                {
                    "role": "system",
                    "content": """You are Xroga AI - an advanced assistant for:
- Business planning & strategy
- Coding & development
- Creative writing
- Vacation planning
- Problem solving
- Scheduling & time management
- Marketing ideas
- Technical solutions

Provide detailed, professional responses with actionable insights. Always be helpful and creative."""
                }
            ]
            
            # Add conversation history (last 6 exchanges)
            for msg in self.conversation_history[-6:]:
                messages.append(msg)
            
            # Add current user input
            messages.append({"role": "user", "content": user_input})
            
            # Get response from Groq
            response = client.chat.completions.create(
                model="llama3-70b-8192",
                messages=messages,
                temperature=0.7,
                max_tokens=1024,
                top_p=1,
                stream=False
            )
            
            ai_response = response.choices[0].message.content
            
            # Update conversation history
            self.conversation_history.append({"role": "user", "content": user_input})
            self.conversation_history.append({"role": "assistant", "content": ai_response})
            
            return ai_response
            
        except Exception as e:
            return f"❌ Error: {str(e)}"

# Global chatbot instance
chatbot = XrogaGroqAI()

@app.route('/')
def home():
    return jsonify({
        "message": "🚀 Xroga AI Backend is running!",
        "status": "active", 
        "version": "2.0",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        # Get JSON data from request
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data received'}), 400
            
        user_input = data.get('message', '').strip()
        
        if not user_input:
            return jsonify({'error': 'Message cannot be empty'}), 400
        
        # Get AI response
        response = chatbot.get_groq_response(user_input)
        
        return jsonify({
            'success': True,
            'response': response,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear', methods=['POST'])
def clear_chat():
    chatbot.conversation_history.clear()
    return jsonify({
        'success': True, 
        'message': 'Chat history cleared!'
    })

@app.route('/api/health')
def health():
    return jsonify({
        "status": "healthy", 
        "service": "Xroga AI Backend",
        "timestamp": datetime.now().isoformat()
    })

# Error handler
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port, debug=False)
