function sendMessage(){

let input = document.getElementById("userInput");
let chatBox = document.getElementById("chatBox");

let message = input.value.trim();

if(!message) return;

// show user message
chatBox.innerHTML += `<p><b>You:</b> ${message}</p>`;
input.value = "";

// loading
chatBox.innerHTML += `<p id="loading"><b>AI:</b> Typing...</p>`;

fetch("/chatbot",{
method:"POST",
headers:{
"Content-Type":"application/json"
},
body:JSON.stringify({message:message})
})
.then(res=>res.json())
.then(data=>{

// remove loading
document.getElementById("loading").remove();

// show AI response
chatBox.innerHTML += `<p><b>AI:</b> ${data.response}</p>`;

// auto scroll
chatBox.scrollTop = chatBox.scrollHeight;

})
.catch(()=>{
chatBox.innerHTML += `<p><b>AI:</b> Error connecting</p>`;
});

}