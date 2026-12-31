import Fourier.StaircaseActiveImages

/-!
# Virtual-cut component of the large exchange program

Both open rectangles and the pending Clifford word now have public
hardware, independent of every logical parameter. The packet field
of the public word is used for wire selection alone. An arbitrary
finite family of amplitude witnesses is substituted when establishing
the ideal action.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget CliffordT Primary Contents Secondary Stream
open Young.Cut.Panel (Plan)

variable {ι : Type} [Fintype ι] {N p r m u b x d j : ℕ} (K : Synthesis.Routine)
    (small : m ≤ 2*N) (pos : 0 < m) (ops : Ops N p r m u)

private def fixed (N p r m u d c q : ℕ) : Pending.Packet Empty (total N p r m u d c q) c q where
  wires := wires N p r m u d c q
  width := Empty.elim
  plan i := i.elim
  first i := i.elim
  last i := i.elim
  lcap i := i.elim
  rcap i := i.elim
  cells := Empty.elim
  table i := i.elim
  context := Empty.elim
  amp := Empty.elim

variable (S : Stage (width N p r b m d u))

def hardware : OpenWord Empty (width N p r b m d u) b m where
  stage := S
  left := program K small pos ops d (Exchange.slots b m) (steps b m)
  right := program K small pos ops d (Exchange.slots b m) (steps b m)
  packet := fixed _ _ _ _ _ _ _ _

def rate (K : Synthesis.Routine) (u j : ℕ) :=
  Padding.gateRate (kernelGate K j) (35988*u) (kernelWire j)

theorem prices {g : ℕ} (poly : r ≤ (N+1)^j) (le : rate K u j ≤ g)
    (shape : ∃ (a : ℕ) (P : Plan a) (A : Shapes P (blockWidth b) (chunks b)),
      S.events = innerSync b x A)
    (active : S.Cells b m (g*(sizeBits N+p)^7)) :
    (hardware K small pos ops S).Cells x (g*(sizeBits N+p)^7) := by
  refine ⟨shape,active,?_,?_⟩ <;>
    exact fun i hi => (per_slot K small pos ops poly i hi).trans
      (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ le))

variable {z : ι ↪ Bits d} {T : ι → Tie m (Exchange.slots b m) (steps b m)}
    {P : Machine.Program} {req : Requests N (width N p r b m d u)}
    {A Z : Point N (width N p r b m d u)} (I : Boundary z T b x A Z)

theorem run {k l s t w : ℕ} (a c e : Machine.Config)
    (left : Machine.Run P A.pc a ((reverse
      (walk K small pos ops d (Exchange.slots b m) (steps b m))).map Machine.token) k)
    (active : Runs P req p r (I.first K small pos ops a) (I.middle K small pos ops c)
      (S.tape (fun _ => []) m b x) l w)
    (phase : Machine.Run P c e
      ((sign N p r m u d (Exchange.slots b m) (steps b m)).map Machine.token) s)
    (right : Machine.Run P e Z.pc
      ((walk K small pos ops d (Exchange.slots b m) (steps b m)).map Machine.token) t) :
    Runs P req p r A Z ((hardware K small pos ops S).tape x) (k+l+(s+t)) w := by
  let test : OpenWord (Pairs T) (width N p r b m d u) b m :=
    ⟨S,(hardware K small pos ops S).left,(hardware K small pos ops S).right,
      packet N p r u z T b x (fun _ _ => 0)⟩
  have eq : (hardware K small pos ops S).tape x = test.tape x := by
    dsimp only [OpenWord.tape,test,hardware,Pending.Packet.circuit,packet,fixed]
  rw [eq]
  exact test.hardware_run (grid K small pos ops z (panels (incoming T)))
    (grid K small pos ops z (panels (outgoing T))) (I.read K small pos ops a)
    (I.exact K small pos ops c e) (I.emit K small pos ops e) left active phase right

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
