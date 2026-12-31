import Fourier.StaircaseActiveStaging

/-!
# Substituting the four pieces of a cut into an event stream

The secondary region allows only ordinary events. Apart from those
events the only timing hypotheses are on the three explicit public
Clifford words. No child area is reserved for the open arrays.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget CliffordT Primary Stream

variable {N p r m u b x d j h : ℕ}
    {P : Machine.Program} {req : Requests N (width N p r b m d u)}
    (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m) (ops : Ops N p r m u)

def ordinary (N q : ℕ) : Routine N q := fun _ _ _ _ _ => False

abbrev rectangleWord (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m)
    (ops : Ops N p r m u) (b d : ℕ) :=
  walk K small pos ops d (Exchange.slots b m) (steps b m)

abbrev signWord (N p r b m d u : ℕ) :=
  sign N p r m u d (Exchange.slots b m) (steps b m)

variable (S : Stage (width N p r b m d u))

def Cut (P : Machine.Program) (req : Requests N (width N p r b m d u))
    (h x : ℕ) (K : Synthesis.Routine) (small : m ≤ 2*N)
    (pos : 0 < m) (ops : Ops N p r m u) (S : Stage (width N p r b m d u))
    (A Z : Point N (width N p r b m d u)) (time peak : ℕ) : Prop :=
  ∃ (ι : Type) (_ : Fintype ι) (z : ι ↪ Bits d)
    (T : ι → Tie m (Exchange.slots b m) (steps b m)) (I : Boundary z T b x A Z)
    (a c e : Machine.Config) (k l s t : ℕ),
    Machine.Run P A.pc a ((reverse (rectangleWord K small pos ops b d)).map Machine.token) k ∧
    k ≤ ((rectangleWord K small pos ops b d).length+2*bits b m)*h ∧
    Region P req p r h b m x S (ordinary _ _)
      (I.first K small pos ops a) (I.middle K small pos ops c) l peak ∧
    Machine.Run P c e ((signWord N p r b m d u).map Machine.token) s ∧
    s ≤ (signWord N p r b m d u).length*h ∧
    Machine.Run P e Z.pc ((rectangleWord K small pos ops b d).map Machine.token) t ∧
    t ≤ ((rectangleWord K small pos ops b d).length+2*bits b m)*h ∧
    time = k+l+(s+t)

variable {K small pos ops S}

theorem Cut.compile {A Z g w} (proof : Cut P req h x K small pos ops S A Z g w) :
    Timed P req p r h A Z ((hardware K small pos ops S).tape x) g w := by
  obtain ⟨ι,inst,z,T,I,a,c,e,k,l,s,t,lr,lk,active,phase,signTime,rr,rt,rfl⟩ := proof
  have center := active.compile (f := fun _ => []) (by intros;contradiction)
  refine ⟨run K small pos ops S I a c e lr center.runs phase rr,?_⟩
  let left : Piece (width N p r b m d u) :=
    ⟨reverse (rectangleWord K small pos ops b d),[],2*bits b m⟩
  let hit : Piece (width N p r b m d u) := ⟨signWord N p r b m d u,[],0⟩
  let right : Piece (width N p r b m d u) :=
    ⟨rectangleWord K small pos ops b d,[],2*bits b m⟩
  change _ ≤ expense ([left] ++ S.tape (fun _ => []) m b x ++ ([hit] ++ [right])) h
  rw [expense_append,expense_append,expense_append,expense_single,expense_single,expense_single]
  simp only [left,right,hit,Nat.add_zero,reverse_length]
  exact Nat.add_le_add (Nat.add_le_add lk center.bounded) (Nat.add_le_add signTime rt)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
