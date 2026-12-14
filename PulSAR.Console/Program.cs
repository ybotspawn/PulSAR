using PulSAR.Core;

// Accessing our core library field
Classifier classifier1 = new Classifier();
// classifier1.SetDebugMode(TextOutputId.VERBOSE);
classifier1.ClassifyText("My name is ybotspawn and I live in Maryland");
classifier1.ReplaceText();
Classifier classifier2 = new Classifier();
// classifier2.SetDebugMode(TextOutputId.VERBOSE);
classifier2.ClassifyText("My name is John Smith and I live in Maryland. Matt Wood met with Dr. O'Neil last week in Baltimore.  The other patients email is mwood@example.com.");
classifier2.ReplaceText();
