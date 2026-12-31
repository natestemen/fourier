import Fourier.StaircaseExchangeTape

/-!
# Matching words, calls and approximation slots on the same tape

Each ordered rectangle is charged one slot per padded cell. The
intervening pending operation needs no approximation budget. The
active and primary recursive lists are computed by concatenation.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Stream Primary

variable {η : Type} {n b m x d : ℕ}

def OpenWord.tape (o : OpenWord η n b m) (x : ℕ) : Tape n :=
  let arr := Array.order (slots b m) (steps b m)
  [⟨reverse (Array.emit o.left arr),[],2*bits b m⟩] ++
    o.stage.tape (fun _ => []) m b x ++
    [⟨o.packet.circuit,[],0⟩,⟨Array.emit o.right arr,[],2*bits b m⟩]

variable (o : OpenWord η n b m)

theorem OpenWord.tape_words (x : ℕ) : words (o.tape x) = o.word := by
  unfold tape
  rw [words_append,words_append,Stage.tape_words]
  simp [words,word,Array.sandwich]

theorem OpenWord.tape_kids (hx : x ≤ b) (big : M ≤ b) (a : o.Cells x d) :
    kids (o.tape x) = insideCalls m b x := by
  unfold tape
  rw [kids_append,kids_append,Stage.tape_kids _ _ [] (fun _ _ => rfl), (o.calls hx big a).2]
  simp [kids]

def innerTicks (b m x : ℕ) := (innerLayout b x).length + 2 + 4*bits b m

theorem OpenWord.tape_ticks (hx : x ≤ b) (big : M ≤ b) (a : o.Cells x d) :
    ticks (o.tape x) = innerTicks b m x := by
  have len := congrArg List.length (o.calls hx big a).1
  rw [List.length_map] at len
  unfold tape
  rw [ticks_append,ticks_append,Stage.tape_ticks _ _ 0 (fun _ _ => rfl),len]
  simp [ticks,innerTicks]
  omega

def Program.tape (p : Program η n b m) (x : ℕ) : Tape n :=
  p.stage.tape (fun t => (p.tie t).tape x) m b x

variable (p : Program η n b m)

theorem Program.tape_words (x : ℕ) : words (p.tape x) = p.word := by
  rw [tape,Stage.tape_words]
  simp only [OpenWord.tape_words,word]

theorem Program.tape_kids (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (a : p.Cells x d) :
    FitsCalls (call b m) (kids (p.tape x)) := by
  rw [tape,Stage.tape_kids _ _ (insideCalls m b x)
    (fun t ht => (p.tie t).tape_kids hx big (a.cut t ht))]
  exact (p.calls hx big wide dense a).2.1

def fee (b m x : ℕ) := (outerLayout b m x).length + 2*innerTicks b m x + 2

theorem Program.tape_ticks (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (a : p.Cells x d) :
    ticks (p.tape x) = fee b m x := by
  have len := congrArg List.length (p.calls hx big wide dense a).1
  rw [List.length_map] at len
  have two : (cuts p.stage.events).length = 2 := by
    obtain ⟨N,P,A,eq⟩ := a.shape
    rw [eq,outerSync,align_cuts]
    exact (outer_schedule A hx big wide).cuts
  rw [tape,Stage.tape_ticks _ _ (innerTicks b m x)
    (fun t ht => (p.tie t).tape_ticks hx big (a.cut t ht)),len,two,fee]

end Fourier.Staircase.Exchange.Budget
