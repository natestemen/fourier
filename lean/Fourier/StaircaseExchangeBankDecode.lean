import Fourier.StaircaseExchangeBankErase

/-!
# Physical loading tests on the padded frontier

An input adapter writes a local processor word and clears exactly
the two accessed fields. Its inverse is used for unloading. The
clearing rule has no dependence on the active branch or sign.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Geometry CliffordT Exterior.Batch Staircase.Cauchy

variable {c m q n t N p r : ℕ} {D : Processor m N p r n} {a b : Frontier}
    {B : Banks c} {s : Array.Slot} {xs : List Array.Slot} {u v : Frame}

def Writes (s : Array.Slot) (xs : List Array.Slot) (h : Bits t)
    (F : Circuit (n+(t+file m c q))) (x : Bits (file m c q)) (y : Bits n) :=
  eval F (ket (string h (fun _ : Fin n => false) x)) = ket (string h y (clear s xs x))

def read (L : Alphabet D) (B : Banks c) (q : ℕ) (s : Array.Slot)
    (xs : List Array.Slot) (a b : Frontier) (h : Bits t) (F G : Circuit (n+(t+file m c q))) :
    Tick m u v → Prop
  | .cell S =>
    (∀ (z : S.Live) i, Writes s xs h F
      (record B q m a (s::xs) (S.crossing.incoming ⟨z.val,i⟩)) (L.first S z i)) ∧
    (∀ (z : S.Live) i, Writes s xs h G
      (record B q m b xs (S.crossing.outgoing ⟨z.val,i⟩)) (L.last S z i))
  | .idle d =>
    (∀ i : d.Key, Writes s xs h F (record B q m a (s::xs) i) L.empty) ∧
    (∀ i : d.Key, Writes s xs h G (record B q m b xs i) L.empty)

variable {L : Alphabet D} {h : Bits t} {F G : Circuit (n+(t+file m c q))} {w : Tick m u v}

abbrev start (n : ℕ) (B : Banks c) (q m : ℕ) (a : Frontier) (xs : List Array.Slot)
    (h : Bits t) {g : Geometry} {f : Frontier} {cs : List Cell} (x : g.Cut f cs) :=
  string h (fun _ : Fin n => false) (record B q m a xs x)

theorem collect (y : Track B q m a (s::xs) u) (pos : Here B s a b w)
    (test : read L B q s xs a b h F G w) (x : u.Data) :
    (∑ j, x j • eval F (ket (start n B q m a (s::xs) h j))) =
      ∑ i, Control.embed (Fin.append h (tag B q a s xs w i)) n (D.input w x i) := by
  cases w with
  | cell S =>
    refine (S.sum_in (fun j => x j • eval F (ket (start n B q m a (s::xs) h j)))).trans ?_
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [Processor.input,L.start,map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have op := test.1 z i
    rw [Writes,input pos (y.advance pos).hits z i] at op
    rw [map_smul,Control.basis]
    exact congrArg (x _ • ·) op
  | idle =>
    refine Finset.sum_congr rfl fun i _ => ?_
    have op := test.1 i
    rw [Writes,(inactive pos xs i).1] at op
    rw [Processor.input,L.blank,map_smul,Control.basis]
    exact congrArg (x _ • ·) op

theorem release (pos : Here B s a b w) (test : read L B q s xs a b h F G w) (x : v.Data) :
    (∑ j, x j • eval G (ket (start n B q m b xs h j))) =
      ∑ i, Control.embed (Fin.append h (tag B q a s xs w i)) n (D.output w x i) := by
  cases w with
  | cell S =>
    refine (S.sum_out (fun j => x j • eval G (ket (start n B q m b xs h j)))).trans ?_
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [Processor.output,L.finish,map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have op := test.2 z i
    rw [Writes,output pos xs z i] at op
    rw [map_smul,Control.basis]
    exact congrArg (x _ • ·) op
  | idle =>
    refine Finset.sum_congr rfl fun i _ => ?_
    have op := test.2 i
    rw [Writes,(inactive pos xs i).2] at op
    rw [Processor.output,L.blank,map_smul,Control.basis]
    exact congrArg (x _ • ·) op

end Fourier.Staircase.Exchange.OpenRun.Padding
